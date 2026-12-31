"""Provide a set of tools used for making prettier Matplotlib plots."""

### General imports
import seaborn as sns

### Local imports
from aerosandbox.tools.pretty_plots.plots import (
    contour as contour,
    pie as pie,
    plot_color_by_value as plot_color_by_value,
    plot_smooth as plot_smooth,
    plot_with_bootstrapped_uncertainty as plot_with_bootstrapped_uncertainty,
)
from aerosandbox.tools.pretty_plots.formatting import show_plot as show_plot, set_ticks as set_ticks, equal as equal
from aerosandbox.tools.pretty_plots.colors import (
    palettes as palettes,
    get_discrete_colors_from_colormap as get_discrete_colors_from_colormap,
    adjust_lightness as adjust_lightness,
    get_last_line_color as get_last_line_color,
    mpl as mpl,
    plt as plt,
)
from aerosandbox.tools.pretty_plots.annotation import hline as hline, vline as vline
from aerosandbox.tools.pretty_plots.threedim import (
    figure3d as figure3d,
    ax_is_3d as ax_is_3d,
    set_preset_3d_view_angle as set_preset_3d_view_angle,
)
from aerosandbox.tools.pretty_plots.quickplot import qp as qp


def set_style():
    """Apply AeroSandbox's default Matplotlib and Seaborn plotting style."""
    sns.set_theme(
        palette=palettes["categorical"],
    )

    mpl.rcParams["figure.dpi"] = 200
    mpl.rcParams["axes.formatter.useoffset"] = False
    mpl.rcParams["contour.negative_linestyle"] = "solid"


set_style()
