"""
Provide a set of tools used for making prettier Matplotlib plots.

Importing it applies AeroSandbox's plotting style (`set_style()`). The code is in `aerosandbox.tools._pretty_plots`,
which sets nothing, for AeroSandbox's own drawings; its modules are also here under their names of 4.x, such as
`aerosandbox.tools.pretty_plots.labellines`.
"""

import importlib
import pkgutil
import sys

from aerosandbox.tools import _pretty_plots
from aerosandbox.tools._pretty_plots import (
    contour as contour,
    pie as pie,
    plot_color_by_value as plot_color_by_value,
    plot_smooth as plot_smooth,
    plot_with_bootstrapped_uncertainty as plot_with_bootstrapped_uncertainty,
    show_plot as show_plot,
    set_ticks as set_ticks,
    equal as equal,
    palettes as palettes,
    get_discrete_colors_from_colormap as get_discrete_colors_from_colormap,
    adjust_lightness as adjust_lightness,
    get_last_line_color as get_last_line_color,
    mpl as mpl,
    plt as plt,
    hline as hline,
    vline as vline,
    figure3d as figure3d,
    ax_is_3d as ax_is_3d,
    set_preset_3d_view_angle as set_preset_3d_view_angle,
    qp as qp,
    set_style as set_style,
)
from aerosandbox.tools._pretty_plots import labellines as labellines

### The modules under their paths of 4.x, the same objects: `import`, `from ... import` and attributes, as before
for _module in pkgutil.walk_packages(_pretty_plots.__path__, f"{_pretty_plots.__name__}."):
    _name = _module.name.removeprefix(f"{_pretty_plots.__name__}.")
    sys.modules[f"{__name__}.{_name}"] = importlib.import_module(_module.name)
    if "." not in _name:
        globals()[_name] = sys.modules[f"{__name__}.{_name}"]

set_style()
