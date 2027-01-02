from aerosandbox.common import AeroSandboxObject
from abc import abstractmethod
from typing import TYPE_CHECKING
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Vectorizable

if TYPE_CHECKING:
    import matplotlib.axes


def _is_table(x) -> bool:
    """Whether data are inputs by name: a dictionary, or a table of pandas (but not a column, which is one input)."""
    return hasattr(x, "items") and np.ndim(x) != 1


def _as_arrays(x_data) -> np.ndarray | dict[str, np.ndarray]:
    """Convert data to an array, or to a dictionary of arrays. It can also be a column or a table of pandas."""
    if _is_table(x_data):
        return {k: np.array(v) for k, v in x_data.items()}
    return np.array(x_data)


class SurrogateModel(AeroSandboxObject):
    """
    An abstract class for a surrogate model, which is effectively a callable.

    A SurrogateModel only has the `__call__` method, and all subclasses must explicitly overwrite
    this. The only reason it is not a callable is that you want to be able to save it to disk
    (via pickling) while also having the capability to save associated data (for example,
    constants associated with a particular model, or underlying data).

    If data is used to generate the SurrogateModel, it should be stored as follows:

    * The independent variable(s) should be stored as SurrogateModel.x_data

      * in the general N-dimensional case, x_data should be a dictionary where keys are variable
        names and values are float/array.

      * in the case of a 1-dimensional input (R^1 -> R^1), x_data should be a float/array.

    * The dependent variable should be stored as SurrogateModel.y_data

      * The type of this variable should be a float or an np.ndarray.

    Even if you don't have any real x_data or y_data to add as SurrogateModel.x_data or
    SurrogateModel.y_data, it's recommended (but not required) that you add values here as
    examples that users can inspect in order to see the data types and array shapes required.
    """

    @abstractmethod
    def __init__(self):
        """
        Initialize the surrogate model.

        SurrogateModel is an abstract class; you should not instantiate it directly.
        """
        pass

    @abstractmethod  # If you subclass SurrogateModel, you must overwrite __call__ so that it's a callable.
    def __call__(
        self, x: Vectorizable | dict[str, Vectorizable]
    ) -> Vectorizable:
        """
        Evaluate the surrogate model at some given input x.

        Parameters
        ----------
        x : Vectorizable | dict[str, Vectorizable]
            The input to the model. The input `x` is of the type:

            * in the general N-dimensional case, a dictionary where keys are variable names and
              values are float/array.
            * in the case of a 1-dimensional input (R^1 -> R^1), a float/array.

        Returns
        -------
        Vectorizable
            The output of the model, evaluated at the given input x.
        """
        ### Perform basic type checking on x, if x_data exists as a reference.
        try:
            x_data_is_dict = isinstance(self.x_data, dict)
            input_is_dict = _is_table(x)

            if x_data_is_dict and not input_is_dict:
                raise TypeError(
                    f"The input to this model should be a dict with: keys {self.input_names()}, values as float or array."
                )

            if input_is_dict and not x_data_is_dict:
                raise TypeError("The input to this model should be a float or array.")
        except AttributeError:  # If x_data does not exist
            pass

    def __repr__(self) -> str:
        input_names = self.input_names()
        if input_names is not None:
            input_description = (
                f"a dict with: keys {input_names}, values as float or array"
            )
        else:
            input_description = "a float or array"
        return "\n".join(
            [
                f"SurrogateModel(x) [R^{self.input_dimensionality()} -> R^1]",
                f"\tInput: {input_description}",
                "\tOutput: float or array",
            ]
        )

    def input_dimensionality(self) -> int:
        """
        Return the number of inputs that should be supplied in x, where x is the input to the
        SurrogateModel.

        Returns
        -------
        int
            The number of inputs that should be supplied in x.
        """
        input_names = self.input_names()
        if input_names is not None:
            return len(input_names)
        else:
            return 1

    def input_names(self) -> list | None:
        """
        Return the keys that should be part of x, if x (the input to this model) is supposed to
        be a dict.

        If x is 1D and simply takes in floats or arrays, or if no x_data exists, returns None.

        Returns
        -------
        list | None
            The keys that should be part of x, or None if x is not a dict.
        """
        try:
            return list(self.x_data.keys())
        except AttributeError:
            return None

    def plot(
        self, resolution: int = 250, *, ax: "matplotlib.axes.Axes | None" = None, show: bool = True
    ) -> "matplotlib.axes.Axes":
        """
        Plot the model's fit alongside its underlying data.

        Only implemented for 1-dimensional models (i.e., models with a single input).

        Parameters
        ----------
        resolution : int
            The number of points at which to sample the model when plotting the fit.
        ax : matplotlib.axes.Axes | None
            The axes to draw on. None: those of a new figure.
        show : bool
            Whether to show the plot.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on.
        """
        import matplotlib.pyplot as plt

        def axis_range(x_data_axis: np.ndarray) -> tuple[float, float]:
            """
            Given the entries of one axis of the independent variable, determine a min/max range over which to plot the fit.
            Args:
                x_data_axis: The entries of one axis of the independent variable, i.e. x_data["x1"].

            Returns: A tuple representing the (min, max) value over which to plot that axis.
            """
            minval = np.min(x_data_axis)
            maxval = np.max(x_data_axis)

            return (minval, maxval)

        if self.input_dimensionality() == 1:
            ### Parse the x_data
            if self.input_names() is not None:
                x_name = next(iter(self.x_data.keys()))
                x_data = next(iter(self.x_data.values()))

                minval, maxval = axis_range(x_data)

                x_fit = np.linspace(minval, maxval, resolution)
                y_fit = self({x_name: x_fit})
            else:
                x_name = "x"
                x_data = self.x_data

                minval, maxval = axis_range(x_data)

                x_fit = np.linspace(minval, maxval, resolution)
                y_fit = self(x_fit)

            ### Plot the 2D figure
            fig = None
            if ax is None:
                fig, ax = plt.subplots(dpi=200)
            ax.plot(
                x_data,
                self.y_data,
                ".k",
                label="Data",
            )
            ax.plot(
                x_fit,
                y_fit,
                "-",
                color="#cb3bff",
                label="Fit",
                zorder=4,
            )
            ax.set_xlabel(x_name)
            ax.set_ylabel(rf"$f({x_name})$")
            ax.set_title(f"Fit of {type(self).__name__}")
            ax.legend()
            if fig is not None:
                fig.tight_layout()
            if show:
                plt.show()
            return ax

        else:
            raise NotImplementedError()
