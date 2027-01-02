import matplotlib.pyplot as plt
from aerosandbox._files import _to_write
from aerosandbox._callers import _user_stacklevel
from matplotlib import ticker as mt
from matplotlib.axis import Axis
from mpl_toolkits.mplot3d import axis3d
from typing import IO, Any, cast
from aerosandbox.tools._pretty_plots.labellines import labelLines
import aerosandbox.numpy as np
from aerosandbox.tools._pretty_plots.threedim import ax_is_3d
from functools import partial
from pathlib import Path
from aerosandbox.tools import string_formatting as sf


def show_plot(
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    zlabel: str | None = None,
    dpi: float | None = None,
    savefig: str | Path | IO[bytes] | list[str | Path | IO[bytes]] | None = None,
    savefig_transparent: bool = False,
    tight_layout: bool = True,
    tight_layout_pad: float = 0.25,
    legend: bool | None = None,
    legend_inline: bool = False,
    legend_frame: bool = True,
    pretty_grids: bool = True,
    set_ticks: bool = True,
    rotate_axis_labels: bool = True,
    rotate_axis_labels_linewidth: int | None = 14,
    label_current_axes_only: bool = False,
    show: bool = True,
):
    """
    Make a matplotlib Figure (and all its constituent Axes) look "nice", then display it.

    Arguments control whether various changes (from the default matplotlib settings) are made
    to the plot.

    One argument in particular, `show` (a boolean), controls whether the plot is displayed.

    Note on `None` vs `""` for string parameters (title, xlabel, ylabel, zlabel):

    - `None` (default): The label is not touched; any existing label is preserved.
    - `""` (empty string): The label is explicitly set to an empty string, clearing any
      existing label.

    Parameters
    ----------
    title : str | None
        If given, sets the title of the plot. If the Figure has multiple axes, this sets the
        Figure-level suptitle instead of setting the individual Axis title.
    xlabel : str | None
        If given, sets the xlabel of axes. By default, applies to all axes in the figure. Use
        `label_current_axes_only=True` to apply only to the current axes (`plt.gca()`).
    ylabel : str | None
        If given, sets the ylabel of axes. By default, applies to all axes in the figure. Use
        `label_current_axes_only=True` to apply only to the current axes (`plt.gca()`).
    zlabel : str | None
        If given, sets the zlabel of 3D axes. By default, applies to all 3D axes in the figure.
        Use `label_current_axes_only=True` to apply only to the current axes (`plt.gca()`).
    dpi : float | None
        If given, sets the dpi (display resolution, in Dots Per Inch) of the Figure.
    savefig : str | Path | IO[bytes] | list[str | Path | IO[bytes]] | None
        If given, saves the figure to the given path(s), or file objects, such as an `io.BytesIO`.

        * If a string is given, saves the figure to that path.
          (E.g., `savefig="my_plot.png"`)

        * If a list of strings is given, saves the figure to each of those paths.
          (E.g., `savefig=["my_plot.png", "my_plot.pdf"]`)
    savefig_transparent : bool
        If True, saves the figure with a transparent background. If False, saves the figure
        with a white background. Only has an effect if `savefig` is not None.
    tight_layout : bool
        If True, calls `plt.tight_layout()` to adjust the spacing of individual Axes. If False,
        skips this step.
    tight_layout_pad : float
        If `tight_layout=True`, sets the padding width between the figure edge and the edges of
        the subplots, as a fraction of the font size. The default here is 0.25, which is well
        below the default of 1.08 in matplotlib. This causes Matplotlib to waste less
        whitespace on padding.
    legend : bool | None
        This value can be True, False, or None.

        * If True, displays a legend on the current Axis.

        * If False, does not add a legend on the current Axis. (However, does not delete any
          existing legends.)

        * If None (default), goes through some logic to determine whether a legend should be
          displayed. If every Axis has only one line, no legend is displayed. If an Axis has
          multiple lines, a legend is (in general) displayed: on the current Axis, or, if that has
          nothing with a label, on those Axes with multiple lines that have labels.
    legend_inline : bool
        Boolean that controls whether an "inline" legend is displayed.

        * If True, displays an "inline" legend, where the labels are next to the lines instead
          of in a box.

        * If False (default), displays a traditional legend.

        Only has an effect if `legend=True` (or `legend=None`, and logic determines that a
        legend should be displayed).
    legend_frame : bool
        Boolean that controls whether a frame (rectangular background box) is displayed around
        the legend. Default is True.
    pretty_grids : bool
        Boolean that controls whether the gridlines are formatted to have linewidths that are
        (subjectively) more readable.
    set_ticks : bool
        Boolean that controls whether the tick and grid locations + labels are formatted to be
        (subjectively) more readable. Works with both linear and log scales, and with both 2D
        and 3D plots. An axis whose ticks or tick labels you set, such as with `plt.xticks()`,
        `ax.set_xticklabels()` or `set_ticks()`, keeps them.
    rotate_axis_labels : bool
        Boolean that controls whether the y-axis labels are rotated to be horizontal and
        wrapped to the specified line width. Default is True.
    rotate_axis_labels_linewidth : int | None
        The maximum line width (in characters) for wrapping y-axis labels when
        `rotate_axis_labels=True`. Default is 14. Set to None to disable wrapping.
    label_current_axes_only : bool
        If True, xlabel/ylabel/zlabel are applied only to the current axes (`plt.gca()`) rather
        than all axes in the figure. This is useful for multi-subplot figures where each
        subplot needs different labels. Default is False for backwards compatibility.
    show : bool
        Boolean that controls whether the plot is displayed after all plot changes are applied.
        Default is True. You may want to set this to False if you want to make additional
        manual changes to the plot before displaying it.

    Returns
    -------
    None
        Completely in-place function. If `show=True` (default), displays the plot after
        applying changes.

    Examples
    --------
    For multi-subplot figures with different labels per axes, set labels on each axes manually
    and use `label_current_axes_only=True` or pass `xlabel=None, ylabel=None` to preserve
    existing labels:

        fig, axes = plt.subplots(2, 1, sharex=True)

        axes[0].plot(x, y1)
        axes[0].set_ylabel("Velocity [m/s]")

        axes[1].plot(x, y2)
        axes[1].set_xlabel("Time [s]")
        axes[1].set_ylabel("Altitude [m]")

        # Preserve per-axes labels by passing None
        show_plot(title="My Plot", xlabel=None, ylabel=None)
    """
    fig = plt.gcf()
    axes = fig.get_axes()
    axes_with_3D = [ax for ax in axes if ax_is_3d(ax)]

    if pretty_grids:
        for ax in axes:
            if not ax.get_label() == "<colorbar>":
                if not ax_is_3d(ax):
                    if any(line.get_visible() for line in ax.get_xgridlines()):
                        ax.grid(True, "major", axis="x", linewidth=1.6)
                        ax.grid(True, "minor", axis="x", linewidth=0.7)
                    if any(line.get_visible() for line in ax.get_ygridlines()):
                        ax.grid(True, "major", axis="y", linewidth=1.6)
                        ax.grid(True, "minor", axis="y", linewidth=0.7)
                else:
                    # Matplotlib's stubs type the x- and y-axes of all Axes as 2D ones
                    axes_3d = cast(list[axis3d.Axis], [ax.xaxis, ax.yaxis, ax.zaxis])
                    for i_ax in axes_3d:
                        # ty infers the values of this untyped dict from its first ones
                        grid_info = cast(dict[str, Any], i_ax._axinfo["grid"])
                        grid_info.update(
                            dict(
                                linewidth=0.7,
                            )
                        )
                        i_ax.set_tick_params(which="minor", color=(0, 0, 0, 0))

    if set_ticks:
        for ax in axes:
            individual_axes_and_limits: dict[Axis, tuple[float, float]] = {
                ax.xaxis: ax.get_xlim(),
                ax.yaxis: ax.get_ylim(),
            }
            if ax_is_3d(ax):
                individual_axes_and_limits[ax.zaxis] = ax.get_zlim()

            for i_ax, lims in individual_axes_and_limits.items():
                # The user's own ticks or labels, such as from `plt.xticks()`, stay (a colorbar sets its own, not the user)
                is_colorbar = ax.get_label() == "<colorbar>"
                keeps_locators = not (i_ax.isDefault_majloc and i_ax.isDefault_minloc or is_colorbar)
                # (Ticks of the user's own places keep matplotlib's labels, as without `show_plot()`)
                keeps_formatters = keeps_locators or not (i_ax.isDefault_majfmt and i_ax.isDefault_minfmt or is_colorbar)

                maj_loc = None
                maj_fmt = None
                min_loc = None
                min_fmt = None

                if i_ax.get_scale() == "log":

                    def linlogfmt(x, pos, ticks=None, default="", base=10):
                        if ticks is None:
                            ticks = [1.0]

                        if x < 0:
                            sign_string = "-"
                            x = -x
                        else:
                            sign_string = ""

                        exponent = np.floor(np.log(x) / np.log(base))
                        coeff = x / base**exponent

                        ### Fix any floating-point error during the floor function
                        if coeff < 1:
                            coeff *= base
                            exponent -= 1
                        elif coeff >= base:
                            coeff /= base
                            exponent += 1

                        for tick in ticks:
                            if np.isclose(coeff, tick):
                                return r"$\mathdefault{%s%g}$" % (sign_string, x)

                        return default

                    def logfmt(x, pos, ticks=[1.0], default="", base=10):
                        if x < 0:
                            sign_string = "-"
                            x = -x
                        else:
                            sign_string = ""

                        exponent = np.floor(np.log(x) / np.log(base))
                        coeff = x / base**exponent

                        ### Fix any floating-point error during the floor function
                        if coeff < 1:
                            coeff *= base
                            exponent -= 1
                        elif coeff >= base:
                            coeff /= base
                            exponent += 1

                        for tick in ticks:
                            if tick == 1:
                                if np.isclose(coeff, 1):
                                    return r"$\mathdefault{%s%s^{%d}}$" % (
                                        sign_string,
                                        base,
                                        exponent,
                                    )
                            else:
                                if np.isclose(coeff, tick):
                                    # return f"${base:.0f} {{\\times 10^{int(exponent)}}}$"
                                    return r"$\mathdefault{%s%g\times%s^{%d}}$" % (
                                        sign_string,
                                        coeff,
                                        base,
                                        exponent,
                                    )
                        return default

                    ratio = lims[1] / lims[0]

                    i_ax.set_tick_params(which="minor", labelsize=8)

                    if ratio < 10:
                        maj_loc = mt.MaxNLocator(
                            nbins=6,
                            steps=[1, 2, 5, 10],
                            min_n_ticks=4,
                        )
                        maj_fmt = mt.ScalarFormatter()

                        class LogAutoMinorLocator(mt.AutoMinorLocator):
                            """
                            Dynamically find minor tick positions based on the positions of
                            major ticks. The scale must be linear with major ticks evenly spaced.
                            """

                            def __call__(self):
                                # `set_minor_locator()` below sets it on an Axis
                                axis = cast(Axis, self.axis)
                                majorlocs = axis.get_majorticklocs()
                                try:
                                    majorstep = majorlocs[1] - majorlocs[0]
                                except IndexError:
                                    # Need at least two major ticks to find minor tick locations
                                    # TODO: Figure out a way to still be able to display minor
                                    # ticks without two major ticks visible. For now, just display
                                    # no ticks at all.
                                    return []

                                if self.ndivs is None:
                                    majorstep_no_exponent = 10 ** (
                                        np.log10(majorstep) % 1
                                    )

                                    if np.isclose(
                                        majorstep_no_exponent, [1.0, 2.5, 5.0, 10.0]
                                    ).any():
                                        ndivs = 5
                                    else:
                                        ndivs = 4
                                else:
                                    ndivs = self.ndivs

                                minorstep = majorstep / ndivs

                                vmin, vmax = axis.get_view_interval()
                                if vmin > vmax:
                                    vmin, vmax = vmax, vmin

                                t0 = majorlocs[0]
                                tmin = ((vmin - t0) // minorstep + 1) * minorstep
                                tmax = ((vmax - t0) // minorstep + 1) * minorstep
                                locs = np.arange(tmin, tmax, minorstep) + t0

                                return self.raise_if_exceeds(locs)

                        min_loc = LogAutoMinorLocator()
                        min_fmt = mt.NullFormatter()

                    elif ratio < 10**1.5:
                        maj_loc = mt.LogLocator(subs=range(1, 10))
                        # if i_ax.axis_name == "x":
                        #     default = r"$^{^|}$"
                        # elif i_ax.axis_name == "y":
                        #     default = r"–"
                        # else:
                        #     default = ""

                        maj_fmt = mt.FuncFormatter(partial(linlogfmt, ticks=[1, 2, 5]))
                        min_loc = mt.LogLocator(
                            numticks=999, subs=(np.arange(10, 100) / 10).tolist()
                        )
                        min_fmt = mt.NullFormatter()
                    elif ratio < 10**2.5:
                        maj_loc = mt.LogLocator()
                        maj_fmt = mt.FuncFormatter(partial(logfmt, ticks=[1]))
                        min_loc = mt.LogLocator(numticks=999, subs=range(1, 10))
                        min_fmt = mt.FuncFormatter(partial(logfmt, ticks=[2, 5]))
                    elif ratio < 10**8:
                        maj_loc = mt.LogLocator()
                        maj_fmt = mt.FuncFormatter(partial(logfmt, ticks=[1]))
                        min_loc = mt.LogLocator(numticks=999, subs=range(1, 10))
                        min_fmt = mt.FuncFormatter(partial(logfmt, ticks=[1]))
                    elif ratio < 10**16:
                        maj_loc = mt.LogLocator()
                        maj_fmt = mt.LogFormatterSciNotation()
                        min_loc = mt.LogLocator(numticks=999, subs=range(1, 10))
                        min_fmt = mt.NullFormatter()
                    else:
                        pass

                elif i_ax.get_scale() == "linear":
                    maj_loc = mt.MaxNLocator(
                        nbins="auto",
                        steps=[1, 2, 5, 10],
                        min_n_ticks=3,
                    )

                    min_loc = mt.AutoMinorLocator()

                else:  # For any other scale, just use the default tick locations
                    continue

                if not keeps_locators and len(i_ax.get_major_ticks()) != 0:  # (Ticks removed stay removed)
                    if maj_loc is not None:
                        i_ax.set_major_locator(maj_loc)
                    if min_loc is not None:
                        i_ax.set_minor_locator(min_loc)

                if not keeps_formatters:
                    if maj_fmt is not None:
                        i_ax.set_major_formatter(maj_fmt)
                    if min_fmt is not None:
                        i_ax.set_minor_formatter(min_fmt)

    ### Determine if a legend should be shown
    legend_axes = [plt.gca()] if axes else []

    if legend is None:
        axes_with_several_lines = [
            ax
            for ax in axes
            if len(ax.get_lines()) > 1
            and not all(  # Unlabeled, as Matplotlib's legend counts them: no label, or one that starts with "_"
                not (label := str(line.get_label())) or label.startswith("_")
                for line in ax.get_lines()
            )
        ]
        legend = len(axes_with_several_lines) > 0

        if legend and not plt.gca().get_legend_handles_labels()[0]:
            legend_axes = [
                ax for ax in axes_with_several_lines if ax.get_legend() is None
            ]

    # Make axis labels if needed
    if label_current_axes_only:
        target_axes = [plt.gca()]
        target_axes_3D = [ax for ax in target_axes if ax_is_3d(ax)]
    else:
        target_axes = axes
        target_axes_3D = axes_with_3D

    if xlabel is not None:
        for ax in target_axes:
            if ax.get_label() != "<colorbar>":
                ax.set_xlabel(xlabel)
    if ylabel is not None:
        for ax in target_axes:
            if ax.get_label() != "<colorbar>":
                ax.set_ylabel(ylabel)
    if zlabel is not None:
        if len(target_axes_3D) == 0:
            import warnings

            warnings.warn(
                "You specified a `zlabel`, but there are no 3D axes in this figure. Ignoring `zlabel`.",
                stacklevel=_user_stacklevel(),
            )

        for ax in target_axes_3D:
            if ax.get_label() != "<colorbar>":
                ax.set_zlabel(zlabel)

    # Rotate axis labels if needed
    if rotate_axis_labels:
        for ax in axes:
            if not ax_is_3d(ax):
                if not ax.get_label() == "<colorbar>":
                    ylabel = ax.get_ylabel()

                    if (rotate_axis_labels_linewidth is not None) and (
                        "\n" not in ylabel
                    ):
                        ylabel = sf.wrap_text_ignoring_mathtext(
                            ylabel,
                            width=rotate_axis_labels_linewidth,
                        )

                    ax.set_ylabel(
                        ylabel,
                        rotation=0,
                        ha="right",
                        va="center",
                    )

    if title is not None:
        if len(axes) > 1:
            plt.suptitle(title)
        else:
            plt.title(title)

    if tight_layout:
        plt.tight_layout(
            pad=tight_layout_pad,
        )

    if legend:
        if legend_inline:  # Display an inline (matplotlib-label-lines) legend instead
            for ax in axes:
                lines = ax.get_lines()
                if len(lines) == 0:
                    continue  # Skip axes with no lines (e.g., colorbar axes)
                labelLines(
                    lines=lines,
                )
        else:  # Display a traditional legend
            for ax in legend_axes:
                ax.legend(frameon=legend_frame)
    if dpi is not None:
        fig.set_dpi(dpi)
    if savefig is not None:
        if not isinstance(savefig, (list, tuple, set)):
            savefig: list[str | Path | IO[bytes]] = [savefig]

        for savefig_i in savefig:
            plt.savefig(_to_write(savefig_i), dpi=dpi, transparent=savefig_transparent)

    if show:
        plt.show()


def set_ticks(
    x_major: float | int | None = None,
    x_minor: float | int | None = None,
    y_major: float | int | None = None,
    y_minor: float | int | None = None,
    z_major: float | int | None = None,
    z_minor: float | int | None = None,
):
    """
    Set the major and minor tick spacings of the current axes.

    Any argument left as None (the default) leaves the corresponding tick locator unchanged.

    Parameters
    ----------
    x_major : float | int | None
        The spacing between major ticks on the x-axis.
    x_minor : float | int | None
        The spacing between minor ticks on the x-axis.
    y_major : float | int | None
        The spacing between major ticks on the y-axis.
    y_minor : float | int | None
        The spacing between minor ticks on the y-axis.
    z_major : float | int | None
        The spacing between major ticks on the z-axis (for 3D plots).
    z_minor : float | int | None
        The spacing between minor ticks on the z-axis (for 3D plots).
    """
    ax = plt.gca()
    if z_major is not None or z_minor is not None:
        if not ax_is_3d(ax):
            raise ValueError("`z_major` and `z_minor` need 3D axes.")
        if z_major is not None:
            ax.zaxis.set_major_locator(mt.MultipleLocator(base=z_major))
        if z_minor is not None:
            ax.zaxis.set_minor_locator(mt.MultipleLocator(base=z_minor))
    if x_major is not None:
        ax.xaxis.set_major_locator(mt.MultipleLocator(base=x_major))
    if x_minor is not None:
        ax.xaxis.set_minor_locator(mt.MultipleLocator(base=x_minor))
    if y_major is not None:
        ax.yaxis.set_major_locator(mt.MultipleLocator(base=y_major))
    if y_minor is not None:
        ax.yaxis.set_minor_locator(mt.MultipleLocator(base=y_minor))


def equal() -> None:
    """
    Set all axes to be equal. Works for both 2D plots and 3D plots.

    Returns
    -------
    None
    """
    ax = plt.gca()

    if not ax_is_3d(ax):
        ax.set_aspect("equal", adjustable="box")

    else:
        ax.set_box_aspect((1, 1, 1))

        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        zlim = ax.get_zlim()

        x_range = abs(xlim[1] - xlim[0])
        x_middle = np.mean(xlim)
        y_range = abs(ylim[1] - ylim[0])
        y_middle = np.mean(ylim)
        z_range = abs(zlim[1] - zlim[0])
        z_middle = np.mean(zlim)

        # The plot bounding box is a sphere in the sense of the infinity
        # norm, hence I call half the max range the plot radius.
        plot_radius = 0.5 * max([x_range, y_range, z_range])

        ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
        ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
        ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])
