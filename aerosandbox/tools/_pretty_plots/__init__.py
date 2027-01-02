"""
The code of `aerosandbox.tools.pretty_plots`, which sets nothing when imported: AeroSandbox's own drawings use it, and
leave the user's settings of Matplotlib as they were (`aerosandbox.tools._drawing_style`).
"""

### General imports
from typing import Any

import seaborn as sns
from cycler import cycler

### Local imports
from aerosandbox.tools._pretty_plots.plots import (
    contour as contour,
    pie as pie,
    plot_color_by_value as plot_color_by_value,
    plot_smooth as plot_smooth,
    plot_with_bootstrapped_uncertainty as plot_with_bootstrapped_uncertainty,
)
from aerosandbox.tools._pretty_plots.formatting import show_plot as show_plot, set_ticks as set_ticks, equal as equal
from aerosandbox.tools._pretty_plots.colors import (
    palettes as palettes,
    get_discrete_colors_from_colormap as get_discrete_colors_from_colormap,
    adjust_lightness as adjust_lightness,
    get_last_line_color as get_last_line_color,
    mpl as mpl,
    plt as plt,
)
from aerosandbox.tools._pretty_plots.annotation import hline as hline, vline as vline
from aerosandbox.tools._pretty_plots.threedim import (
    figure3d as figure3d,
    ax_is_3d as ax_is_3d,
    set_preset_3d_view_angle as set_preset_3d_view_angle,
)
from aerosandbox.tools._pretty_plots.quickplot import qp as qp


### AeroSandbox's settings of Matplotlib, which `set_style()` applies: those of `sns.set_theme()` (its defaults, with
### AeroSandbox's palette), and three of its own. Computed once, as the drawings apply them each time.
_STYLE: dict[Any, Any] = {  # Keys of Any: Matplotlib types the names of its settings as a Literal
    **sns.plotting_context("notebook"),
    **sns.axes_style("darkgrid", rc={"font.family": "sans-serif"}),
    "axes.prop_cycle": cycler("color", sns.color_palette(palettes["categorical"])),
    "figure.dpi": 200,
    "axes.formatter.useoffset": False,
    "contour.negative_linestyle": "solid",
}


def set_style() -> None:
    """Apply AeroSandbox's default Matplotlib and Seaborn plotting style."""
    mpl.rcParams.update(_STYLE)
