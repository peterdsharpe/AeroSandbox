from typing import Callable, Sequence
import matplotlib.pyplot as plt
from matplotlib.typing import ColorType

import numpy as np
from aerosandbox.tools.statistics import time_series_uncertainty_quantification as tsuq
from aerosandbox.tools._pretty_plots._utilities.natural_univariate_spline import (
    _SplineDegree,
)


def plot_with_bootstrapped_uncertainty(
    x: np.ndarray,
    y: np.ndarray,
    ci: float | Sequence[float] | np.ndarray | None = 0.95,
    x_stdev: None | float = 0.0,
    y_stdev: None | float = None,
    color: ColorType | None = None,
    draw_data: bool = True,
    label_line: bool | str = "Best Estimate",
    label_ci: bool = True,
    label_data: bool | str = "Raw Data",
    line_alpha: float = 0.9,
    ci_to_alpha_mapping: Callable[[float], float] = lambda ci: 0.8 * (1 - ci) ** 0.4,
    n_bootstraps=2000,
    n_fit_points=500,
    spline_degree: _SplineDegree = 3,
    normalize: bool = True,
    x_log_scale: bool = False,
    y_log_scale: bool = False,
):
    """
    Plot a bootstrapped spline fit of a dataset, with confidence intervals, on the current axes.

    Bootstrap-resamples the data using `bootstrap_fits()`, plots the median fit as a
    best-estimate line, shades the requested confidence intervals, and optionally draws the raw
    data points.

    Parameters
    ----------
    x : np.ndarray
        The independent variable of the dataset. A 1D NumPy array.
    y : np.ndarray
        The dependent variable of the dataset. A 1D NumPy array.
    ci : float | Sequence[float] | np.ndarray | None
        The confidence interval(s) to plot, each in the range (0, 1). If None, no confidence
        intervals are plotted.
    x_stdev : None | float
        The standard deviation of the noise in `x`. If None, it is estimated from the data.
    y_stdev : None | float
        The standard deviation of the noise in `y`. If None, it is estimated from the data.
    color : ColorType | None
        The color of the line and confidence intervals. If None, the next color in the current
        color cycle is used.
    draw_data : bool
        Whether to plot the raw data points.
    label_line : bool | str
        The legend label for the best-estimate line.
    label_ci : bool
        Whether to add legend labels for the confidence intervals.
    label_data : bool | str
        The legend label for the raw data points.
    line_alpha : float
        The opacity of the best-estimate line.
    ci_to_alpha_mapping : Callable[[float], float]
        A function that maps a confidence interval value to the opacity of its shaded region.
    n_bootstraps
        The number of bootstrap resamples to create.
    n_fit_points
        The number of points at which to evaluate the bootstrapped spline fits.
    spline_degree
        The degree of the splines to fit: 1 to 5.
    normalize : bool
        Whether to normalize the data before fitting. See `bootstrap_fits()`.
    x_log_scale : bool
        If True, fits in log-transformed x-space, and sets the x-axis to a log scale.
    y_log_scale : bool
        If True, fits in log-transformed y-space, and sets the y-axis to a log scale.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        A tuple of (x_fit, y_bootstrap_fits), where x_fit is a 1D array of the x-values at
        which the splines were evaluated, and y_bootstrap_fits is a 2D array of shape
        (n_bootstraps, len(x_fit)) with the corresponding spline y-values.
    """
    x = np.array(x)
    y = np.array(y)

    ### Log-transform the data if desired
    if x_log_scale:
        x = np.log(x)
    if y_log_scale:
        y = np.log(y)

    ### Make sure `ci` is a 1D NumPy array
    ci = np.array([] if ci is None else ci, ndmin=1)

    ### Make sure `ci` is sorted
    ci = np.sort(ci)

    ### Make sure `ci` is in bounds
    if not (np.all(ci > 0) and np.all(ci < 1)):
        raise ValueError(
            "Confidence interval values in `ci` should all be in the range of (0, 1)."
        )

    ### Do the bootstrap fits
    x_fit, y_bootstrap_fits = tsuq.bootstrap_fits(
        x=x,
        y=y,
        x_noise_stdev=x_stdev,
        y_noise_stdev=y_stdev,
        n_bootstraps=n_bootstraps,
        fit_points=n_fit_points,
        spline_degree=spline_degree,
        normalize=normalize,
    )

    ### Undo the log-transform if desired
    if x_log_scale:
        x = np.exp(x)
        x_fit = np.exp(x_fit)
    if y_log_scale:
        y = np.exp(y)
        y_bootstrap_fits = np.exp(y_bootstrap_fits)

    ### Plot the best-estimator line
    (line,) = plt.plot(
        x_fit,
        np.nanquantile(y_bootstrap_fits, q=0.5, axis=0),
        color=color,
        label=label_line,
        zorder=2,
        alpha=line_alpha,
    )
    if color is None:
        color = line.get_color()

    if x_log_scale:
        plt.xscale("log")
    if y_log_scale:
        plt.yscale("log")

    ### Plot the confidence intervals
    if len(ci) != 0:
        ### Using the method of equal-tails confidence intervals
        lower_quantiles = np.concatenate([[0.5], (1 - ci) / 2])
        upper_quantiles = np.concatenate([[0.5], 1 - (1 - ci) / 2])

        lower_ci = np.nanquantile(y_bootstrap_fits, q=lower_quantiles, axis=0)
        upper_ci = np.nanquantile(y_bootstrap_fits, q=upper_quantiles, axis=0)

        for i, ci_val in enumerate(ci):
            alpha = ci_to_alpha_mapping(ci_val)
            plt.fill_between(
                x_fit,
                lower_ci[i],
                lower_ci[i + 1],
                label=f"{ci_val:.0%} CI" if label_ci else None,
                color=color,
                alpha=alpha,
                linewidth=0,
                zorder=1.5,
            )
            plt.fill_between(
                x_fit,
                upper_ci[i],
                upper_ci[i + 1],
                color=color,
                alpha=alpha,
                linewidth=0,
                zorder=1.5,
            )

    ### Plot the data
    if draw_data:
        plt.plot(
            x,
            y,
            ".k",
            label=label_data,
            alpha=0.25,
            markersize=5,
            markeredgewidth=0,
            zorder=1,
        )
    return x_fit, y_bootstrap_fits


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    np.random.seed(0)

    ### Generate data
    x = np.linspace(0, 20, 1001)
    y_true = np.sin(x - 5)  # np.sin(x)

    y_stdev = 0.5

    y_noisy = y_true + y_stdev * np.random.randn(len(x))

    ### Plot spline regression
    fig, ax = plt.subplots(dpi=300)
    x_fit, y_bootstrap_fits = plot_with_bootstrapped_uncertainty(
        x,
        y_noisy,
        ci=[0.75, 0.95],
        label_line="Best Estimate",
        label_data="Data (True Function + Noise)",
    )
    ax.plot(x, y_true, "k--", label="True Function (Hidden)", alpha=0.8, zorder=1)
    plt.legend(ncols=2)

    p.show_plot("Spline Bootstrapping Test", r"$x$", r"$y$", legend=False)

    ### Generate data
    x = np.geomspace(10, 1000, 1000)
    y_true = 3 * x**0.5

    y_stdev = 0.1

    y_noisy = y_true * y_stdev * np.random.lognormal(size=len(x))

    fig, ax = plt.subplots()
    x_fit, y_bootstrap_fits = plot_with_bootstrapped_uncertainty(
        x,
        y_noisy,
        ci=[0.75, 0.95],
        label_line="Best Estimate",
        label_data="Data (True Function + Noise)",
        # normalize=False,
        x_log_scale=True,
        y_log_scale=True,
    )
    p.show_plot()
