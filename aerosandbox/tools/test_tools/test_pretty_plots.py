"""
Checks that the plots show the right data, with the right labels, and not how they look.
"""

import io
import subprocess
import sys
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import seaborn as sns
from matplotlib.patches import Wedge
from matplotlib.ticker import MaxNLocator, MultipleLocator
from matplotlib.font_manager import findfont
from matplotlib.text import Annotation, Text

import aerosandbox.tools.pretty_plots as p

X = np.linspace(0, 1, 50)


def legend_texts(ax):
    return [text.get_text() for text in ax.get_legend().get_texts()]


### `show_plot()`


def test_show_plot_labels(tmp_path):
    fig, axes = plt.subplots(1, 2)
    axes[0].set_ylabel("Mine")
    plt.colorbar(plt.cm.ScalarMappable(cmap="viridis"), ax=axes[1], label="Color")
    plt.sca(axes[1])
    buffer = io.BytesIO()  # A file object, which matplotlib takes, as in 4.6
    files = [tmp_path / "plot.png", str(tmp_path / "plot.svg"), buffer]
    p.show_plot("Title", "Time [s]", None, dpi=50, savefig=files, show=False)

    assert fig.get_suptitle() == "Title"
    assert [ax.get_xlabel() for ax in axes] == ["Time [s]", "Time [s]"]
    assert axes[0].get_ylabel() == "Mine"
    assert fig.axes[2].get_ylabel() == "Color" and fig.axes[2].get_xlabel() == ""
    assert fig.get_dpi() == 50
    assert plt.imread(files[0]).shape[:2] == tuple(50 * fig.get_size_inches()[::-1])
    assert "<svg" in (tmp_path / "plot.svg").read_text()
    assert buffer.getvalue().startswith(b"\x89PNG")

    p.show_plot(ylabel="Speed [m/s]", label_current_axes_only=True, show=False)
    assert [ax.get_ylabel() for ax in axes] == ["Mine", "Speed [m/s]"]
    with pytest.warns(UserWarning, match="no 3D axes"):
        p.show_plot(zlabel="z", show=False)


def test_show_plot_title_and_3D_labels():
    _, ax = p.figure3d()
    ax.plot(X, X, X)
    p.show_plot("Title", "x", "y", "z", show=False)
    assert ax.get_title() == "Title"
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()) == ("x", "y", "z")


@pytest.mark.parametrize(
    "limits, labels",
    [
        ((1, 5), {2: "2", 3: "3"}),  # Labels that are plain numbers
        ((1, 20), {2: "2", 3: "", 5: "5", 10: "10"}),
        ((1, 100), {1: "10^{0}", 10: "10^{1}", 100: "10^{2}"}),
        ((1e-4, 1e2), {1e-3: "10^{-3}", 1: "10^{0}"}),
        ((1e-6, 1e6), {1: "10^{0}"}),
    ],
)
def test_show_plot_ticks_of_log_scales(limits, labels):
    """The labels of the ticks, by the number of decades that the axis has"""
    _, ax = plt.subplots()
    ax.loglog(limits, limits)
    ax.set(xlim=limits, ylim=limits)
    p.show_plot(show=False)
    for axis in (ax.xaxis, ax.yaxis):
        ticks = {
            float(tick.get_loc()): tick.label1.get_text()
            for tick in axis.get_major_ticks()
        }
        for value, label in labels.items():
            text = ticks[min(ticks, key=lambda x: abs(np.log(x / value)))]
            text = text.replace(r"$\mathdefault{", "").removesuffix("}$")
            assert text == label
        assert len(axis.get_minorticklocs()) > 3


def test_show_plot_keeps_ticks_that_are_removed():
    _, ax = plt.subplots()
    ax.plot(X, X)
    ax.set_xticks([])
    p.show_plot(show=False)
    assert len(ax.get_xticks()) == 0 and len(ax.get_yticks()) > 2


def test_show_plot_keeps_the_ticks_and_labels_that_the_user_set():
    """It replaced them, so that a map of the year with its months had only the label "Jan. 1"."""
    _, axes = plt.subplots(1, 3)
    for ax in axes:
        ax.plot([0, 365], [0, 1])
    plt.sca(axes[0])
    plt.xticks([0, 91, 182, 274], ["Jan. 1", "Apr. 1", "Jul. 1", "Oct. 1"])
    plt.sca(axes[1])
    p.set_ticks(y_major=0.25)
    plt.colorbar(plt.cm.ScalarMappable(cmap="viridis"), ax=axes[2])
    p.show_plot(show=False)
    assert [label.get_text() for label in axes[0].get_xticklabels()] == ["Jan. 1", "Apr. 1", "Jul. 1", "Oct. 1"]
    assert isinstance(axes[1].yaxis.get_major_locator(), MultipleLocator)
    # The others get their own, also the colorbar's
    assert isinstance(axes[0].yaxis.get_major_locator(), MaxNLocator)
    assert isinstance(axes[2].xaxis.get_major_locator(), MaxNLocator)
    assert isinstance(axes[2].figure.axes[-1].yaxis.get_major_locator(), MaxNLocator)
    # On a log axis, ticks of its own places keep matplotlib's labels, without those of `show_plot()` between them
    texts = []
    for shows in (False, True):
        _, ax = plt.subplots()
        ax.loglog([1, 100], [1, 100])
        ax.set_xticks([1, 3, 10, 30, 100])
        if shows:
            p.show_plot(show=False)
        texts.append([label.get_text() for label in ax.xaxis.get_ticklabels(which="both")])
    assert texts[1] == texts[0]


def test_show_plot_puts_legend_on_axes_with_labels():
    """The legend used to go on the last axes, where it was empty if only the first had labels."""
    _, ax = plt.subplots(1, 3)
    for a in ax[:2]:
        a.plot(X, X, label="a")
        a.plot(X, X**2, label="b")
    user_legend = ax[1].legend(title="mine")
    ax[2].plot(X, X)
    p.show_plot(show=False)

    assert legend_texts(ax[0]) == ["a", "b"]
    assert ax[1].get_legend() is user_legend
    assert ax[2].get_legend() is None


def test_show_plot_prefers_current_axes_for_legend():
    _, ax = plt.subplots(1, 2)
    for a in ax:
        a.plot(X, X, label="a")
        a.plot(X, X**2, label="b")
    p.show_plot(show=False)
    assert ax[0].get_legend() is None
    assert legend_texts(ax[1]) == ["a", "b"]


def test_show_plot_lines_with_empty_labels():
    """Lines with an empty label are unlabeled, as Matplotlib's legend counts them. Indexing the label raised."""
    _, ax = plt.subplots()
    ax.plot(X, X, label="")
    ax.plot(X, X**2, label="")
    p.show_plot(show=False)
    assert ax.get_legend() is None


@pytest.mark.parametrize("legend", [None, True, False])
def test_show_plot_legend_of_a_single_line(legend):
    _, ax = plt.subplots()
    ax.plot(X, X, label="a")
    p.show_plot(show=False, legend=legend)
    assert (ax.get_legend() is not None) == bool(legend)


def test_show_plot_inline_legend():
    """This used to fail if the figure had axes without lines, such as a colorbar."""
    _, ax = plt.subplots()
    ax.plot(X, X, label="a")
    ax.plot(X, X**2, label="b")
    plt.colorbar(plt.cm.ScalarMappable(cmap="viridis"), ax=ax)
    p.show_plot(show=False, legend_inline=True)
    assert sorted(text.get_text() for text in ax.texts) == ["a", "b"]
    assert ax.get_legend() is None


### Other formatting


def test_set_ticks():
    _, ax = p.figure3d()
    ax.set(xlim=(0, 4), ylim=(0, 4), zlim=(0, 4))
    p.set_ticks(2, 1, 1, 0.5, 4, 2)
    for axis, major, minor in [(ax.xaxis, 2, 1), (ax.yaxis, 1, 0.5), (ax.zaxis, 4, 2)]:
        major_ticks = axis.get_majorticklocs()
        assert np.diff(major_ticks) == pytest.approx(major)
        all_ticks = np.sort(np.concatenate([major_ticks, axis.get_minorticklocs()]))
        assert np.diff(all_ticks) == pytest.approx(minor)

    _, ax = plt.subplots()  # Gave an AttributeError
    with pytest.raises(ValueError, match="3D axes"):
        p.set_ticks(x_major=1, z_major=1)
    assert not isinstance(ax.xaxis.get_major_locator(), MultipleLocator)  # Unchanged


def test_equal():
    _, ax = plt.subplots()
    p.equal()
    assert ax.get_aspect() == 1

    _, ax = p.figure3d()
    ax.set(xlim=(0, 10), ylim=(1, 3), zlim=(-1, 1))
    p.equal()
    assert (ax.get_xlim(), ax.get_ylim(), ax.get_zlim()) == ((0, 10), (-3, 7), (-5, 5))


def test_figure3d_and_its_views():
    _, axes = p.figure3d(nrows=1, ncols=2)
    assert all(p.ax_is_3d(ax) for ax in axes)

    _, ax = p.figure3d()
    p.set_preset_3d_view_angle("top")
    assert (ax.elev, ax.azim) == (90, -90)
    p.set_preset_3d_view_angle("left_isometric")
    assert ax.elev == pytest.approx(35.264, abs=1e-3)  # arcsin(1 / sqrt(3))
    with pytest.raises(ValueError, match="'top'"):
        p.set_preset_3d_view_angle("nope")  # ty: ignore[invalid-argument-type]  # On purpose

    plt.subplots()
    assert not p.ax_is_3d()
    with pytest.raises(Exception, match="non-3D"):
        p.set_preset_3d_view_angle("top")


def test_hline_and_vline():
    _, ax = plt.subplots()
    assert p.hline(3, text="limit", color="crimson") is ax
    assert p.vline(5, text="stall", text_kwargs={"fontsize": 5}) is ax
    p.vline(6)
    horizontal, vertical, _ = ax.get_lines()
    assert list(np.asarray(horizontal.get_ydata())) == [3, 3]
    assert list(np.asarray(vertical.get_xdata())) == [5, 5]
    assert [text.get_text() for text in ax.texts] == ["limit", "stall"]
    horizontal_text, vertical_text = ax.texts
    assert isinstance(horizontal_text, Annotation)
    assert isinstance(vertical_text, Annotation)
    assert horizontal_text.xy == (0.5, 3) and horizontal_text.get_color() == "crimson"
    assert vertical_text.xy == (5, 0.5) and vertical_text.get_fontsize() == 5


def test_colors():
    colors = p.get_discrete_colors_from_colormap("viridis", N=3, upper_bound=0.5)
    assert colors == pytest.approx(np.array(plt.get_cmap("viridis")([0, 0.25, 0.5])))

    assert p.adjust_lightness("red", 0.5) == pytest.approx((0.5, 0, 0))
    assert p.adjust_lightness("#800000", 100) == pytest.approx((1, 1, 1))

    _, ax = plt.subplots()
    assert p.get_last_line_color() == p.palettes["categorical"][0]  # Without lines
    ax.plot([0, 1], [0, 1], color="darkorchid")
    ax.plot([0, 1], [1, 0], color="crimson")
    assert p.get_last_line_color() == "crimson"


def test_set_style_reapplies_defaults():
    """set_style() should restore AeroSandbox's plotting defaults."""
    with mpl.rc_context():
        mpl.rcParams.update(mpl.rcParamsDefault)
        p.set_style()
        assert mpl.rcParams["axes.grid"] is True
        assert mpl.rcParams["figure.dpi"] == 200
        assert mpl.rcParams["contour.negative_linestyle"] == "solid"
        styled = dict(mpl.rcParams)
        mpl.rcParams.update(mpl.rcParamsDefault)  # The same as seaborn's theme, of which its settings are computed once
        sns.set_theme(palette=p.palettes["categorical"])
        mpl.rcParams.update({"figure.dpi": 200, "axes.formatter.useoffset": False, "contour.negative_linestyle": "solid"})
        assert dict(mpl.rcParams) == styled


def _drawings() -> dict[str, Any]:
    """Each public drawing method of the package that draws with Matplotlib in AeroSandbox's style, as a call."""
    import aerosandbox as asb
    from aerosandbox.library.regulations.far_part_23 import flight_envelope, plot_flight_envelope
    from aerosandbox.structures.tube_spar_bending import TubeSparBendingStructure

    airfoil = asb.Airfoil("naca2412")
    wing = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 0, 0], chord=1, airfoil=airfoil),
                                           asb.WingXSec(xyz_le=[0.2, 3, 0.2], chord=0.5, airfoil=airfoil)])
    airplane = asb.Airplane(wings=[wing])
    polars = asb.Airfoil("naca2412")
    polars.CL_function = polars.CD_function = polars.CM_function = lambda alpha, Re, mach: 0.01 * alpha
    opti = asb.Opti()
    beam = TubeSparBendingStructure(opti=opti, length=5, diameter_function=0.1, wall_thickness_function=1e-3,
                                    force_per_length=100.0, n_points=10)
    beam = opti.solve(verbose=False)(beam)
    inviscid = asb.AirfoilInviscid(airfoil=airfoil.repanel(30), op_point=asb.OperatingPoint(velocity=1, alpha_deg=5))
    envelope = flight_envelope(mass=1000, wing_area=15, mean_geometric_chord=1.5, CL_max=1.5, CL_min=-0.8, CLa=5.5,
                               V_cruise_EAS=60, V_dive_EAS=80)
    return {
        "Airfoil.draw": lambda: airfoil.draw(show=False),
        "Airfoil.plot_polars": lambda: polars.plot_polars(Res=[1e6], show=False),
        "Airplane.draw": lambda: airplane.draw(backend="matplotlib", show=False),
        "Airplane.draw_wireframe": lambda: airplane.draw_wireframe(show=False),
        "Airplane.draw_three_view": lambda: airplane.draw_three_view(style="3d", show=False),
        "TubeSparBendingStructure.draw": lambda: beam.draw(show=False),
        "AirfoilInviscid.draw_streamlines": lambda: inviscid.draw_streamlines(res=20, show=False),
        "plot_flight_envelope": lambda: plot_flight_envelope(envelope, show=False),
    }


@pytest.mark.parametrize("name", [
    "Airfoil.draw", "Airfoil.plot_polars", "Airplane.draw", "Airplane.draw_wireframe", "Airplane.draw_three_view",
    "TubeSparBendingStructure.draw", "AirfoilInviscid.draw_streamlines", "plot_flight_envelope",
])
def test_drawings_leave_the_users_settings(name, monkeypatch):
    """
    A drawing is in AeroSandbox's style, also what is drawn later (ticks and fonts, at `savefig()`), and puts the user's
    settings back after; the user's own import of `pretty_plots`, even after a drawing, still sets the style.
    """
    import sys

    import aerosandbox.tools

    draw = _drawings()[name]
    monkeypatch.delitem(sys.modules, "aerosandbox.tools.pretty_plots")  # A script that has not imported it
    monkeypatch.delattr(aerosandbox.tools, "pretty_plots")
    plt.close("all")
    with mpl.rc_context():
        mpl.rcParams.update(mpl.rcParamsDefault)
        mpl.rcParams.update({"font.size": 20, "grid.color": "red", "figure.dpi": 50, "font.family": "serif"})
        before = dict(mpl.rcParams)
        draw()
        assert dict(mpl.rcParams) == before
        figure = plt.gcf()
        assert figure.dpi == 200
        figure.savefig(io.BytesIO())
        ax = figure.axes[0]
        if not hasattr(ax, "zaxis"):  # 3D axes draw their grids by their own settings
            assert [tick.gridline.get_color() for tick in ax.xaxis.get_major_ticks()] == ["white"] * len(
                ax.xaxis.get_major_ticks())
        assert not [text for text in figure.findobj(Text) if "Serif" in findfont(text.get_fontproperties())]
        import aerosandbox.tools.pretty_plots  # noqa: F401

        assert mpl.rcParams["figure.dpi"] == 200
    plt.close("all")


@pytest.mark.parametrize(
    "form",
    [
        "import aerosandbox.tools.pretty_plots.labellines as ll; labelLines = ll.labelLines",
        "from aerosandbox.tools.pretty_plots.labellines import labelLines",
    ],
)
def test_paths_of_4x_after_a_drawing(form):
    """
    In a fresh process, after a drawing: the paths of 4.x to the modules of `pretty_plots` give the same objects, and
    set the style; the statistics tools that use them set nothing when imported.
    """
    script = f"""
import pickle
import matplotlib as mpl
import aerosandbox as asb
import aerosandbox.tools.statistics.time_series_uncertainty_quantification
dpi = mpl.rcParams["figure.dpi"]
asb.Airfoil("naca0012").draw(show=False)
assert mpl.rcParams["figure.dpi"] == dpi != 200, "a style was left"
{form}
from aerosandbox.tools import pretty_plots as p
import aerosandbox.tools._pretty_plots.labellines as private
assert labelLines is p.labellines.labelLines is private.labelLines
import aerosandbox.tools.pretty_plots.threedim
assert aerosandbox.tools.pretty_plots.threedim.figure3d is p.figure3d
assert pickle.loads(pickle.dumps(p.set_style)) is p.set_style
assert mpl.rcParams["figure.dpi"] == 200, "the import set no style"
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


### Pie charts


@pytest.mark.parametrize(
    "sort_by, order",
    [
        ("values", "bca"),
        ("names", "abc"),
        (None, "cab"),
        (np.array([2, 0, 1]), "abc"),  # This used to raise an error.
    ],
    ids=str,
)
def test_pie(sort_by, order):
    _, ax = plt.subplots()
    drawn_on = p.pie(
        values=[2, 5, 1],
        names=["c", "a", "b"],
        colors=["red", "green", "blue"],
        sort_by=sort_by,
        center_text="Mass",
        label_format=lambda name, value, percentage: (
            f"{name}: {value:g} ({percentage})"
        ),
    )
    assert drawn_on is ax
    values = {"a": 5, "b": 1, "c": 2}
    # Matplotlib itself adds an empty label to each slice.
    *labels, center = [text.get_text() for text in ax.texts if text.get_text()]
    assert center == "Mass"
    for label, wedge, name in zip(labels, ax.patches, order, strict=True):
        assert label == f"{name}: {values[name]} ({100 * values[name] / 8})"
        assert isinstance(wedge, Wedge)
        assert wedge.theta2 - wedge.theta1 == pytest.approx(360 * values[name] / 8)
        color = {"a": "green", "b": "blue", "c": "red"}[name]
        assert wedge.get_facecolor() == mpl.colors.to_rgba(color)


def test_pie_of_series_with_another_index():
    """Names and colors go with the values by position, not by index label."""
    _, ax = plt.subplots()
    data = [("values", [2, 5, 1]), ("names", "cab"), ("colors", ["r", "g", "b"])]
    series: dict[str, Any] = {  # pandas data, which users pass
        key: pd.Series(list(column), index=[10, 11, 12]) for key, column in data
    }
    p.pie(**series, sort_by="values")
    assert [text.get_text() for text in ax.texts if text.get_text()] == list("bca")
    colors = [wedge.get_facecolor() for wedge in ax.patches]
    assert colors == [mpl.colors.to_rgba(color) for color in "brg"]


def test_pie_errors():
    with pytest.raises(ValueError, match="sort_by"):
        p.pie(values=[3, 1], names=["a", "b"], sort_by="not_a_valid_option")  # ty: ignore[invalid-argument-type]  # On purpose
    with pytest.raises(ValueError):
        p.pie(values=[3, 1], names=["a", "b", "c"])
    with pytest.raises(ValueError, match="needs `colors`"):
        p.pie(values=[3, 1], names=["a", "b"], sort_by="colors")


### Lines


@pytest.mark.parametrize("function_of", [None, "x", "y"])
def test_plot_smooth(function_of):
    """The line goes through the points, in the units of the axes."""
    _, ax = plt.subplots()
    x = np.array([0, 100, 200, 300, 500, 600.0])
    y = (x / 1000) ** 2
    x_smooth, y_smooth = p.plot_smooth(
        x, y, "o-", function_of=function_of, label="a", color="crimson"
    )
    assert np.interp(x, x_smooth, y_smooth) == pytest.approx(y, abs=1e-3)

    points, line = ax.get_lines()
    assert np.array_equal(points.get_xydata(), np.stack([x, y], axis=1))
    assert np.array_equal(line.get_xydata(), np.stack([x_smooth, y_smooth], axis=1))
    assert ax.get_legend_handles_labels()[1] == ["a"]
    assert line.get_color() == points.get_color() == "crimson"


def test_plot_smooth_arguments():
    y = X[::10] ** 2
    for args in [(y,), (y, "--"), (np.arange(5), y), (np.arange(5), y, "--")]:
        x_smooth, y_smooth = p.plot_smooth(*args, resample_resolution=60)
        assert len(x_smooth) == 60
        assert np.interp(range(5), x_smooth, y_smooth) == pytest.approx(y, abs=2e-3)

    y_nan = np.insert(y, 2, np.nan)
    x_smooth, y_smooth = p.plot_smooth(y_nan, drop_nans=True)
    assert y_smooth[-1] == pytest.approx(y[-1])
    # Without `drop_nans`, and with a point given twice in a row, as with `function_of`: these used to raise
    for y_odd in (y_nan, np.insert(y, 2, y[2])):
        x_smooth, y_smooth = p.plot_smooth(np.arange(6), y_odd)
        assert not np.any(np.isnan(y_smooth)) and y_smooth[-1] == pytest.approx(y[-1])

    with pytest.raises(ValueError, match="function_of"):  # Was: UnboundLocalError
        p.plot_smooth(y, function_of="z")  # ty: ignore[invalid-argument-type]  # On purpose
    for args in [(), (y, y, "-", y)]:
        with pytest.raises(ValueError, match="syntax"):
            p.plot_smooth(*args)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_plot_smooth_with_few_points(n):
    x = np.linspace(0, 1, n)
    x_smooth, y_smooth = p.plot_smooth(x, x**2)
    assert y_smooth[-1] == pytest.approx(1)
    if n >= 3:  # The parabola goes through (0.5, 0.25)
        assert np.interp(0.5, x_smooth, y_smooth) == pytest.approx(0.25, abs=0.02)


def test_plot_color_by_value():
    _, ax = plt.subplots()
    x, y, c = np.array([0, 1, 2]), np.array([5, 6, 4]), np.array([0, 10, 20])
    lines, _, colorbar = p.plot_color_by_value(
        x, y, c=c, cmap="viridis", clim=(5, 25), colorbar=True, colorbar_label="C"
    )
    assert [list(line.get_xdata()) for line in lines] == [[0, 1], [1, 2]]
    assert [list(line.get_ydata()) for line in lines] == [[5, 6], [6, 4]]
    viridis = plt.get_cmap("viridis")  # The averages of the segments are 5 and 15.
    assert [line.get_color() for line in lines] == [viridis(0.0), viridis(0.5)]
    assert (colorbar.vmin, colorbar.vmax) == (5, 25)
    assert colorbar.ax.get_ylabel() == "C"

    lines, _, colorbar = p.plot_color_by_value(x, y, c=c, label="a")
    assert colorbar is None
    assert ax.get_legend_handles_labels()[1] == ["a"]


@pytest.mark.parametrize("log_scale", [False, True])
def test_plot_with_bootstrapped_uncertainty(log_scale):
    np.random.seed(0)
    _, ax = plt.subplots()
    x = np.geomspace(1, 5, 200)
    if log_scale:
        y = 3 * x**2 * np.exp(0.1 * np.random.randn(200))
    else:
        y = 3 * x + 0.1 * np.random.randn(200)
    x_fit, y_fits = p.plot_with_bootstrapped_uncertainty(
        x,
        y,
        ci=[0.9, 0.5],
        y_stdev=0.12,
        n_bootstraps=30,
        n_fit_points=20,
        x_log_scale=log_scale,
        y_log_scale=log_scale,
    )
    assert x_fit.shape == (20,) and y_fits.shape == (30, 20)
    line, data = ax.get_lines()
    y_true = 3 * x_fit**2 if log_scale else 3 * x_fit
    assert line.get_xdata() == pytest.approx(x_fit)
    assert line.get_ydata() == pytest.approx(np.median(y_fits, axis=0))
    # Three standard errors of a cubic fit of 200 points, at its ends
    assert line.get_ydata() == pytest.approx(y_true, rel=3 * 0.1 * (16 / 200) ** 0.5)
    assert data.get_ydata() == pytest.approx(y)
    assert ax.get_yscale() == ("log" if log_scale else "linear")
    assert ax.get_legend_handles_labels()[1] == [
        "Best Estimate",
        "50% CI",
        "90% CI",
        "Raw Data",
    ]
    # From the 5% to the 25% quantile, for example, at each point
    band = np.asarray(ax.collections[2].get_paths()[0].vertices)
    for quantile in (0.05, 0.25):
        for corner in zip(x_fit, np.quantile(y_fits, quantile, axis=0)):
            assert np.min(np.linalg.norm(band - corner, axis=1)) < 1e-9

    with pytest.raises(ValueError, match="Confidence"):
        p.plot_with_bootstrapped_uncertainty(x, y, ci=95)


@pytest.mark.parametrize("argument", ["ext", "bbox", "check_finite"])
def test_spline_deprecated_arguments(argument):
    from aerosandbox.tools._pretty_plots._utilities.natural_univariate_spline import (
        NaturalUnivariateSpline,
    )

    x = np.linspace(0, 1, 10)
    with pytest.warns(DeprecationWarning, match=argument) as record:
        NaturalUnivariateSpline(x, x**2, **{argument: 0})  # ty: ignore[invalid-argument-type]  # One argument, by name
    assert record[0].filename == __file__  # Python only shows it if it is in user code


### Contours

GRID = np.meshgrid(np.linspace(1, 2, 10), np.linspace(1, 3, 12))


def test_contour():
    _, ax = plt.subplots()
    x, y = GRID
    lines, filled, colorbar = p.contour(
        x, y, x + y, [2.5, 3, 4], colorbar_label="Sum", x_log_scale=True
    )
    # This call used to raise an error, although the message of that error suggested it.
    assert list(lines.levels) == list(filled.levels) == [2.5, 3, 4]
    points = np.concatenate([path.vertices for path in lines.get_paths()])
    assert np.min(np.abs(np.sum(points, axis=1)[:, None] - [2.5, 3, 4]), axis=1) == (
        pytest.approx(0, abs=1e-9)
    )
    assert colorbar.ax.get_ylabel() == "Sum"
    assert (ax.get_xscale(), ax.get_yscale()) == ("log", "linear")
    assert {text.get_text() for text in lines.labelTexts} <= {"2.5", "3", "4"}

    plt.figure()
    p.contour(x, colorbar=False, linelabels=False)  # Only a matrix
    assert plt.gca().get_xlim() == (0, 9) and plt.gca().get_ylim() == (0, 11)
    with pytest.raises(ValueError, match="signature"):
        p.contour(x, y)
    with pytest.raises(ValueError, match="'Z' are NaN"):
        p.contour(x, y, np.nan * x)


@pytest.mark.parametrize("log_scale", [False, True])
@pytest.mark.parametrize("kind", ["points", "mask", "NaN"])
def test_contour_of_points_that_are_not_on_a_grid(kind, log_scale):
    x, y = GRID
    z = x + y
    kwargs: dict[str, Any] = {}
    if kind == "points":
        args = [a.flatten() for a in (x, y, z)]
    elif kind == "mask":
        args = (x, y, z)
        kwargs["mask"] = x < 1.8
    else:
        args = (x, y, np.where(x < 1.8, z, np.nan))
        kwargs["drop_nans"] = True
    lines, _, _ = p.contour(
        *args, levels=[3, 3.5], x_log_scale=log_scale, y_log_scale=log_scale, **kwargs
    )
    points = lines.get_paths()[0].vertices
    assert len(points) > 5
    assert np.sum(points, axis=1) == pytest.approx(3, abs=1e-9)
    if kind != "points":
        assert np.max(points[:, 0]) < 1.8

    kwargs["drop_nans"] = True
    with pytest.raises(ValueError, match="max_side_length_nondim"):
        p.contour(*args, max_side_length_nondim=1e-3, **kwargs)


@pytest.mark.parametrize("decades", [0, 0.5, 1.8, 3, 12])
def test_contour_z_log_scale(decades):
    """The levels cover the data, also if they are constant, which used to raise an error."""
    x, y = GRID
    z = 5 * 10 ** (decades * (x - 1))
    lines, _, colorbar = p.contour(x, y, z, z_log_scale=True)
    assert isinstance(colorbar.norm, mpl.colors.LogNorm)
    if decades > 0:
        levels = lines.levels[(lines.levels > 5) & (lines.levels < np.max(z))]
        assert len(levels) >= 6
        steps = np.diff(np.log(levels))
        assert steps == pytest.approx(steps[0])

    with pytest.raises(ValueError, match="positive"):
        p.contour(x, y, z - 5, z_log_scale=True)


### `qp()`


def test_quickplot(monkeypatch):
    """It gets the labels of the axes from the code that calls it."""
    go = pytest.importorskip("plotly.graph_objects")
    from aerosandbox.tools.pretty_plots import qp

    figures = []
    monkeypatch.setattr(go.Figure, "show", lambda self, **kwargs: figures.append(self))
    time, speed = np.arange(3), np.arange(3) ** 2
    qp(speed)
    qp(time, speed)
    qp(time, speed, 2 * speed)
    qp(
        time,
        speed == 1,
        orthographic=False,
    )

    one, two, three, with_keyword = figures
    assert one.layout.yaxis.title.text == "speed"
    assert (two.layout.xaxis.title.text, two.layout.yaxis.title.text) == (
        "time",
        "speed",
    )
    assert with_keyword.layout.title.text == "QuickPlot: time vs. speed == 1"
    assert with_keyword.layout.yaxis.title.text == "speed == 1"
    assert three.layout.scene.zaxis.title.text == "2 * speed"
    assert three.layout.title.text == "QuickPlot: time vs. speed vs. 2 * speed"
    data = three.data[0]
    for actual, expected in [(data.x, time), (data.y, speed), (data.z, 2 * speed)]:
        assert np.array_equal(actual, expected)
