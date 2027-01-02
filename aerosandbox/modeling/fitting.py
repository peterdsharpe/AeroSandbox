import sys
import numpy as _onp
import aerosandbox.numpy as np
from aerosandbox.numpy._dispatch import read_batch
from aerosandbox.numpy.typing import Vectorizable
from aerosandbox.optimization.opti import Opti
from typing import Callable, Literal, Mapping, Sequence
from aerosandbox.modeling.surrogate_model import SurrogateModel, _as_arrays
from aerosandbox.modeling.validity import _called_by_user, _declare
import copy


class FittedModel(SurrogateModel):
    """
    A formula of your choice, fitted to data with any number of inputs and one output.

    An optimization finds the parameters of the formula, so write it with `aerosandbox.numpy`.

    You can evaluate this model at a given point by calling it just like a function, e.g.:

    >>> x_data = np.linspace(1, 10, 50)
    >>> my_fitted_model = FittedModel(
    ...     model=lambda x, p: p["a"] * x ** p["b"],
    ...     x_data=x_data,
    ...     y_data=2 * x_data**1.5,
    ...     parameter_guesses={"a": 1, "b": 1},
    ...     parameter_bounds={"b": (0.5, 3)},
    ...     verbose=False,
    ... )
    >>> x = 4.0
    >>> y = my_fitted_model(x)  # 16

    The input to the model (`x` in the example above) is of the type:

    * in the general N-dimensional case, a dictionary where keys are variable names and values
      are float/array.
    * in the case of a 1-dimensional input (R^1 -> R^1), a float/array.

    If you're not sure what the input type of `my_fitted_model` should be, just do:

    >>> print(my_fitted_model)  # Displays the valid input type to the model

    The output of the model (`y` in the example above) is always a float or array.

    See the documentation of the parameters for more details on how to instantiate and use
    FittedModel.

    Notes
    -----
    One might have expected a fitted model to be a literal Python function rather than a Python
    class - the benefit of having FittedModel as a class rather than a function is that you can
    easily save (pickle) classes including data (e.g. parameters, x_data, y_data), but you can't
    do that with functions. And, because the FittedModel class has a `__call__` method, you can
    basically still just think of it like a function.

    Since the model itself is a function, saving a FittedModel to a file needs
    `.save(allow_pickle=True)`.
    """

    def __init__(
        self,
        model: Callable[
            [np.ndarray | dict[str, np.ndarray], Mapping[str, Vectorizable]], np.ndarray
        ],
        x_data: np.ndarray | dict[str, np.ndarray],
        y_data: np.ndarray,
        parameter_guesses: dict[str, float],
        parameter_bounds: dict[str, Sequence[float | None]] | None = None,
        residual_norm_type: Literal["L1", "L2", "Linf"] = "L2",
        fit_type: Literal["best", "upper bound", "lower bound"] = "best",
        weights: np.ndarray | None = None,
        put_residuals_in_logspace: bool = False,
        verbose=True,
    ):
        """
        Fit an analytical model to n-dimensional unstructured data using an
        automatic-differentiable optimization approach.

        Parameters
        ----------
        model : Callable[[np.ndarray | dict[str, np.ndarray], Mapping[str, Vectorizable]], np.ndarray]
            The model that you want to fit your dataset to. This is a callable with syntax
            f(x, p) where:

            * x is a dict of independent variables. Same format as x_data [dict of 1D ndarrays
              of length n].

              * If the model is one-dimensional (e.g. f(x1) instead of f(x1, x2, x3...)), you can
                instead interpret x as a 1D ndarray. (If you do this, just give `x_data` as an
                array.)

            * p is a dict of parameters. Same format as param_guesses [dict with syntax
              param_name:param_value].

            Model should return a 1D ndarray of length n.

            Basically, if you've done it right:

            >>> model(x_data, parameter_guesses)

            should evaluate to a 1D ndarray where each x_data is mapped to something analogous
            to y_data. (The fit will likely be bad at this point, because we haven't yet
            optimized on param_guesses - but the types should be happy.)

            Model should use aerosandbox.numpy operators.

            The model is not allowed to make any in-place changes to the input `x`. The most
            common way this manifests itself is if someone writes something to the effect of
            `x += 3` or similar. Instead, write `x = x + 3`.
        x_data : np.ndarray | dict[str, np.ndarray]
            Values of the independent variable(s) in the dataset to be fitted. This is a
            dictionary; syntax is {var_name:var_data}.

            * If the model is one-dimensional (e.g. f(x1) instead of f(x1, x2, x3...)), you can
              instead supply x_data as a 1D ndarray. (If you do this, just treat `x` as an array
              in your model, not a dict.)
        y_data : np.ndarray
            Values of the dependent variable in the dataset to be fitted. [1D ndarray of
            length n]
        parameter_guesses : dict[str, float]
            A dict of fit parameters. Syntax is {param_name:param_initial_guess}.

            * Parameters will be initialized to the values set here; all parameters need an
              initial guess.

            * param_initial_guess is a float; note that only scalar parameters are allowed.
        parameter_bounds : dict[str, Sequence[float | None]] | None, optional
            A dict of bounds on fit parameters. Syntax is {"param_name":(min, max)}.

            * May contain only a subset of param_guesses if desired.

            * Use None to represent one-sided constraints (i.e. (None, 5)).
        residual_norm_type : Literal["L1", "L2", "Linf"], optional
            What error norm should we minimize to optimize the fit parameters? Options:

            * "L1": minimize the L1 norm or sum(abs(error)). Less sensitive to outliers.

            * "L2": minimize the L2 norm, also known as the Euclidean norm, or
              sqrt(sum(error ** 2)). The default.

            * "Linf": minimize the L_infinity norm or max(abs(error)). More sensitive to
              outliers.
        fit_type : Literal["best", "upper bound", "lower bound"], optional
            Should we find the model of best fit (i.e. the model that minimizes the specified
            residual norm), or should we look for a model that represents an upper/lower bound
            on the data (useful for robust surrogate modeling, so that you can put bounds on
            modeling error):

            * "best": finds the model of best fit. Usually, this is what you want.

            * "upper bound": finds a model that represents an upper bound on the data (while
              still trying to minimize the specified residual norm).

            * "lower bound": finds a model that represents a lower bound on the data (while
              still trying to minimize the specified residual norm).
        weights : np.ndarray | None, optional
            Weights for data points. If not supplied, weights are assumed to be uniform.

            * Weights are automatically normalized. [1D ndarray of length n]
        put_residuals_in_logspace : bool, optional
            Whether to optimize using the logarithmic error as opposed to the absolute error
            (useful for minimizing percent error).

            Note: If any data, or any outputs of the fitted model, are zero or negative, this will
            raise an error!
        verbose : bool, optional
            Should the progress of the optimization solve that is part of the fitting be
            displayed? See `aerosandbox.Opti.solve(verbose=)` syntax for more details.

        Returns
        -------
        FittedModel
            A model in the form of a FittedModel object. Some things you can do:

            >>> my_fitted_model = FittedModel(...)
            >>> y = my_fitted_model(x)  # evaluate the FittedModel at new x points
            >>> my_fitted_model.parameters  # directly examine the optimal parameter values found
            >>> my_fitted_model.plot()  # plot the fit
        """
        super().__init__()

        ##### Prepare all inputs, check types/sizes.

        ### Flatten all inputs
        def flatten(input):
            return np.array(input).flatten()

        x_data = _as_arrays(x_data)
        if isinstance(x_data, dict):
            x_data = {k: flatten(v) for k, v in x_data.items()}
        else:
            x_data = flatten(x_data)
        y_data = flatten(y_data)
        n_datapoints = np.length(y_data)

        ### Handle weighting
        if weights is None:
            weights = np.ones(n_datapoints)
        else:
            weights = flatten(weights)
        sum_weights = np.sum(weights)
        def value_of(x):
            """
            The values of data, for checks: also of tensors and unknowns, those of each case of a batch of `vmap()`, but none
            where JAX traces them (NaN).
            """
            cases = read_batch(x)
            if cases is not None:
                return cases
            return np.full(np.shape(x), 1.0) if np.library_of(x) == "jax" and np.is_symbolic(x) else np.get_value(x)

        if np.any(value_of(sum_weights) <= 0):
            raise ValueError("The weights must sum to a positive number!")
        if np.any(value_of(weights) < 0):
            raise ValueError(
                "No entries of the weights vector are allowed to be negative!"
            )
        weights = weights / np.sum(weights)  # Normalize weights so that they sum to 1.

        ### Check format of parameter_bounds input
        if parameter_bounds is None:
            parameter_bounds = {}
        for param_name, v in parameter_bounds.items():
            if param_name not in parameter_guesses.keys():
                raise ValueError(
                    f'A parameter name (key = "{param_name}") in parameter_bounds was not found in parameter_guesses.'
                )
            if not np.length(v) == 2:
                raise ValueError(
                    "Every value in parameter_bounds must be a tuple in the format (lower_bound, upper_bound). "
                    "For one-sided bounds, use None for the unbounded side."
                )

        ### If putting residuals in logspace, check positivity
        if put_residuals_in_logspace:
            if not np.all(value_of(y_data) > 0):
                raise ValueError(
                    "You can't fit a model with residuals in logspace if y_data is not entirely positive!"
                )

        ### Check dimensionality of inputs to fitting algorithm
        relevant_inputs = {
            "y_data": y_data,
            "weights": weights,
        }
        if isinstance(x_data, dict):
            relevant_inputs.update(x_data)
        else:
            relevant_inputs["x_data"] = x_data

        for key, value in relevant_inputs.items():
            # Check that the length of the inputs are consistent
            series_length = np.length(value)
            if not series_length == n_datapoints:
                raise ValueError(
                    f'The supplied data series "{key}" has length {series_length}, but y_data has length {n_datapoints}.'
                )
            if np.any(np.isnan(value_of(value))):
                raise ValueError(
                    f'The supplied data series "{key}" contains NaN. Remove these data points first.'
                )

        ##### Formulate and solve the fitting optimization problem

        ### Initialize an optimization environment
        opti = Opti()

        ### Initialize the parameters as optimization variables
        params = {}
        for param_name, param_initial_guess in parameter_guesses.items():
            if param_name in parameter_bounds:
                params[param_name] = opti.variable(
                    init_guess=param_initial_guess,
                    lower=parameter_bounds[param_name][0],
                    upper=parameter_bounds[param_name][1],
                )
            else:
                params[param_name] = opti.variable(
                    init_guess=param_initial_guess,
                )

        ### Evaluate the model at the data points you're trying to fit
        x_data_original = copy.deepcopy(
            x_data
        )  # Make a copy of x_data so that you can determine if the model did in-place operations on x and tattle on the user.

        try:
            y_model = model(x_data, params)  # Evaluate the model
        except Exception as e:
            raise Exception(
                """
            There was an error when evaluating the model you supplied with the x_data you supplied.
            Likely possible causes:
                * Your model() does not have the call syntax model(x, p), where x is the x_data and p are parameters.
                * Your model should take in p as a dict of parameters, but it does not.
                * Your model assumes x is an array-like but you provided x_data as a dict, or vice versa.
            See the docstring of FittedModel() if you have other usage questions or would like to see examples.
            """
            ) from e

        try:  ### If the model did in-place operations on x_data, throw an error
            x_data_is_unchanged = np.all(x_data == x_data_original)
        except ValueError:  # A ValueError is raised when comparing dicts of arrays; compare series-by-series instead.
            if isinstance(x_data, dict):
                x_data_is_unchanged = np.all(
                    [
                        np.all(x_series == x_series_original)
                        for x_series, x_series_original in zip(
                            x_data.values(), x_data_original.values()
                        )
                    ]
                )
            else:
                x_data_is_unchanged = np.all(
                    [
                        x_series == x_series_original
                        for x_series, x_series_original in zip(x_data, x_data_original)
                    ]
                )
        if not np.all(value_of(x_data_is_unchanged)):
            raise TypeError(
                "model(x_data, parameter_guesses) did in-place operations on x, which is not allowed!"
            )
        if (
            y_model is None
        ):  # Make sure that y_model actually returned something sensible
            raise TypeError(
                "model(x_data, parameter_guesses) returned None, when it should've returned a 1D ndarray."
            )

        ### Compute how far off you are (error)
        if not put_residuals_in_logspace:
            error = y_model - y_data
        else:
            # Keep the model very slightly always positive during the solve, so that log() doesn't NaN.
            error = np.log(np.fmax(y_model, 1e-300)) - np.log(y_data)

        ### Set up the optimization problem to minimize some norm(error), which looks different depending on the norm used:
        if residual_norm_type.lower() == "l1":  # Minimize the L1 norm
            abs_error = opti.variable(
                init_guess=0, shape=np.length(y_data)
            )  # Make the abs() of each error entry an opt. var.
            opti.subject_to(
                [
                    abs_error >= error,
                    abs_error >= -error,
                ]
            )
            opti.minimize(np.sum(weights * abs_error))

        elif residual_norm_type.lower() == "l2":  # Minimize the L2 norm
            opti.minimize(np.sum(weights * error**2))

        elif residual_norm_type.lower() == "linf":  # Minimize the L-infinity norm
            linf_value = opti.variable(
                init_guess=0
            )  # Make the value of the L-infinity norm an optimization variable
            linf_weights = weights / np.max(weights)
            opti.subject_to(
                [
                    linf_value >= linf_weights * error,
                    linf_value >= -linf_weights * error,
                ]
            )
            opti.minimize(linf_value)

        else:
            raise ValueError("Bad input for the 'residual_type' parameter.")

        ### Add in the constraints specified by fit_type, which force the model to stay above / below the data points.
        if fit_type == "best":
            pass
        elif fit_type == "upper bound":
            opti.subject_to(y_model >= y_data)
        elif fit_type == "lower bound":
            opti.subject_to(y_model <= y_data)
        else:
            raise ValueError("Bad input for the 'fit_type' parameter.")

        ### Solve
        sol = opti.solve(verbose=verbose)

        if put_residuals_in_logspace and np.any(
            np.logical_and(value_of(weights) > 0, value_of(sol(y_model)) <= 0)
        ):
            raise ValueError(
                "You can't fit a model with residuals in logspace if its outputs are not entirely positive! "
                "Supply `parameter_guesses` for which the model is positive at all points of `x_data`."
            )

        ##### Construct a FittedModel

        ### Create a vector of solved parameters
        params_solved = {}
        for param_name in params:
            try:
                params_solved[param_name] = sol(params[param_name])
            except Exception:
                params_solved[param_name] = np.nan

        ### Store all the data and inputs
        self.model = model
        self.x_data = x_data
        self.y_data = y_data
        self.parameters = params_solved
        self.parameter_guesses = parameter_guesses
        self.parameter_bounds = parameter_bounds
        self.residual_norm_type = residual_norm_type
        self.fit_type = fit_type
        self.weights = weights
        self.put_residuals_in_logspace = put_residuals_in_logspace

    def __call__(self, x):
        super().__call__(x)
        output = self.model(x, self.parameters)
        if _called_by_user() and np.is_symbolic(x):  # The box of the data, with the result, as in `InterpolatedModel`
            names, data = self._inputs_of_data()
            inputs = [x[name] for name in names] if isinstance(self.x_data, dict) else [x]
            ranges = [(_onp.min(d), _onp.max(d)) for d in data]
            _declare(
                "FittedModel",
                {n: (i, *r) for n, i, r in zip(names, inputs, ranges) if r[0] < r[1]},
                "The box of its data",
                sys._getframe(1),
                output=output,
            )
        return output

    def _inputs_of_data(self) -> tuple[list[str], _onp.ndarray]:
        """The names of the inputs ("x" for a model of one), and their data: an array with a row for each."""
        if isinstance(self.x_data, dict):
            names = list(self.x_data)
            return names, _onp.array([self.x_data[n] for n in names], dtype=float)
        return ["x"], _onp.array([self.x_data], dtype=float)

    def distance_to_data(self, x: Vectorizable | dict[str, Vectorizable]) -> Vectorizable:
        """
        Return the squared Mahalanobis distance of a point from the data that this model was fitted to.

        This is (x - m)^T C^+ (x - m), with the mean m and the covariance C of the inputs of the data, both weighted by
        the fit's `weights`, and C^+ the inverse of C. So it is 1 at one standard deviation from the mean, along any
        axis of the data's spread, and 9 at three. It is a quadratic function of x: C-infinity and convex, with exact
        derivatives. So a constraint such as `opti.subject_to(model.distance_to_data(x) <= 9)` keeps an optimum near
        the data. Directions in which the data do not vary at all (such as an input with only one value) do not count:
        C^+ is the pseudo-inverse.

        Parameters
        ----------
        x : Vectorizable | dict[str, Vectorizable]
            A point, or several, as for calling the model: a dictionary of the inputs by their names, or for a model of
            one input, its value.

        Returns
        -------
        Vectorizable
            The squared distance [-], for each point.

        Examples
        --------
        >>> x_data = np.linspace(0, 10, 101)
        >>> model = FittedModel(
        ...     model=lambda x, p: p["a"] * x,
        ...     x_data=x_data,
        ...     y_data=2 * x_data,
        ...     parameter_guesses={"a": 1},
        ...     verbose=False,
        ... )
        >>> opti = asb.Opti()
        >>> x = opti.variable(init_guess=5)
        >>> opti.maximize(model(x))
        >>> opti.subject_to(model.distance_to_data(x) <= 1)  # Within one standard deviation of the data's mean, 5
        >>> round(opti.solve(verbose=False)(x), 2)  # The standard deviation is 2.9
        7.92
        """
        names, data = self._inputs_of_data()
        weights = _onp.asarray(self.weights, dtype=float)
        mean = data @ weights
        centered = data - mean[:, None]
        inverse = _onp.linalg.pinv((centered * weights) @ centered.T, hermitian=True)
        inputs = [x[name] for name in names] if isinstance(x, dict) else [x]
        d = [i - float(m) for i, m in zip(inputs, mean)]
        distance = 0.0
        for i in range(len(d)):
            distance = distance + float(inverse[i, i]) * d[i] ** 2
            for j in range(i):
                distance = distance + 2 * float(inverse[i, j]) * d[i] * d[j]
        return distance

    def goodness_of_fit(
        self,
        type: Literal[
            "R^2",
            "mean_absolute_error",
            "mae",
            "L1",
            "root_mean_squared_error",
            "rms",
            "L2",
            "max_absolute_error",
            "Linf",
        ] = "R^2",
    ) -> float:
        """
        Return a metric of the goodness of the fit.

        The means and sums are weighted by the fit's `weights`, as statistics texts weight them for a weighted fit: each
        point counts as the fit counted it. Without weights, these are the plain means and sums.

        Parameters
        ----------
        type : str, optional
            Type of metric to use for goodness of fit. One of:

            * "R^2": The weighted coefficient of determination, 1 - sum(w (y - f)^2) / sum(w (y - y_mean)^2), with the
              weighted mean y_mean = sum(w y) / sum(w). Strictly speaking, only mathematically rigorous to use this for
              linear fits.

              https://en.wikipedia.org/wiki/Coefficient_of_determination

            * "mean_absolute_error" or "mae" or "L1": The weighted mean absolute error of the fit.

            * "root_mean_squared_error" or "rms" or "L2": The root of the weighted mean squared error
              of the fit.

            * "max_absolute_error" or "Linf": The maximum deviation of the fit from any of the
              data points, whatever its weight.

        Returns
        -------
        float
            The metric of the goodness of the fit.
        """
        w = self.weights  # (They sum to 1)
        if type == "R^2":
            y_mean = np.sum(w * self.y_data)

            SS_tot = np.sum(w * (self.y_data - y_mean) ** 2)

            y_model = self(self.x_data)

            SS_res = np.sum(w * (self.y_data - y_model) ** 2)

            R_squared = 1 - SS_res / SS_tot

            return R_squared

        elif type == "mean_absolute_error" or type == "mae" or type == "L1":
            return np.sum(w * np.abs(self.y_data - self(self.x_data)))

        elif type == "root_mean_squared_error" or type == "rms" or type == "L2":
            return np.sqrt(np.sum(w * (self.y_data - self(self.x_data)) ** 2))

        elif type == "max_absolute_error" or type == "Linf":
            return np.max(np.abs(self.y_data - self(self.x_data)))

        else:
            valid_types = [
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

            valid_types_formatted = [
                f'    * "{valid_type}"' for valid_type in valid_types
            ]

            raise ValueError(
                "Bad value of `type`! Valid values are:\n"
                + "\n".join(valid_types_formatted)
            )
