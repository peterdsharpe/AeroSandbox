import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import aerosandbox.tools.pretty_plots as p


def test_show_plot_legend_inline_with_colorbar_axes():
    """
    show_plot(legend_inline=True) should not crash when the figure contains
    an axes with no lines (e.g., a colorbar axes).
    """
    fig, ax = plt.subplots()
    x = np.linspace(0, 1, 100)
    ax.plot(x, x, label="a")
    ax.plot(x, x**2, label="b")

    sm = plt.cm.ScalarMappable(cmap="viridis")
    plt.colorbar(sm, ax=ax)

    p.show_plot(show=False, legend_inline=True)

    plt.close(fig)


def test_pie_sort_by_array():
    """
    `sort_by` is documented to accept "an array of numbers corresponding to
    each pie slice"; passing a NumPy array should not crash.
    """
    fig, ax = plt.subplots()
    p.pie(
        values=[3, 1, 2],
        names=["a", "b", "c"],
        sort_by=np.array([2, 0, 1]),
    )
    plt.close(fig)


def test_pie_sort_by_string_options():
    for sort_by in ["values", "names", None]:
        fig, ax = plt.subplots()
        p.pie(
            values=[3, 1, 2],
            names=["a", "b", "c"],
            sort_by=sort_by,
        )
        plt.close(fig)


def test_pie_sort_by_invalid_string():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        p.pie(
            values=[3, 1, 2],
            names=["a", "b", "c"],
            sort_by="not_a_valid_option",
        )
    plt.close(fig)


def test_plot_smooth_invalid_function_of():
    """An invalid `function_of` should raise ValueError, not UnboundLocalError."""
    fig, ax = plt.subplots()
    x = np.linspace(0, 1, 10)
    with pytest.raises(ValueError, match="function_of"):
        p.plot_smooth(x, x**2, function_of="z")
    plt.close(fig)


def test_plot_smooth_valid_function_of():
    for function_of in [None, "x", "y"]:
        fig, ax = plt.subplots()
        x = np.linspace(0, 1, 10)
        x_resample, y_resample = p.plot_smooth(
            x, x**2, function_of=function_of
        )
        assert np.all(np.isfinite(x_resample))
        assert np.all(np.isfinite(y_resample))
        plt.close(fig)


def test_contour_z_log_scale_constant_z():
    """contour(z_log_scale=True) should not crash when Z is constant."""
    fig, ax = plt.subplots()
    X, Y = np.meshgrid(np.linspace(0, 1, 10), np.linspace(0, 1, 10))
    Z = 5.0 * np.ones_like(X)
    p.contour(X, Y, Z, z_log_scale=True)
    plt.close(fig)


def test_contour_z_log_scale_normal():
    fig, ax = plt.subplots()
    X, Y = np.meshgrid(np.linspace(0, 1, 10), np.linspace(0, 1, 10))
    Z = 10 ** (X + Y)
    p.contour(X, Y, Z, z_log_scale=True)
    plt.close(fig)


def test_contour_z_log_scale_nonpositive_z_raises():
    fig, ax = plt.subplots()
    X, Y = np.meshgrid(np.linspace(0, 1, 10), np.linspace(0, 1, 10))
    Z = X - 0.5  # Contains nonpositive values
    with pytest.raises(ValueError, match="positive"):
        p.contour(X, Y, Z, z_log_scale=True)
    plt.close(fig)


def test_get_last_line_color():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], color="darkorchid")
    (line,) = ax.plot([0, 1], [1, 0], color="crimson")
    assert p.get_last_line_color() == line.get_color() == "crimson"
    plt.close(fig)


def test_get_last_line_color_no_lines():
    """With no lines on the axes, falls back to a palette color without crashing."""
    fig, ax = plt.subplots()
    color = p.get_last_line_color()
    assert color is not None
    plt.close(fig)


def test_set_style_reapplies_defaults():
    """set_style() should restore AeroSandbox's plotting defaults."""
    original_rcparams = matplotlib.rcParams.copy()

    try:
        matplotlib.rcParams.update(matplotlib.rcParamsDefault)
        p.set_style()

        assert matplotlib.rcParams["axes.facecolor"] == "#EAEAF2"
        assert matplotlib.rcParams["axes.grid"] is True
        assert matplotlib.rcParams["figure.dpi"] == 200
        assert matplotlib.rcParams["axes.formatter.useoffset"] is False
        assert matplotlib.rcParams["contour.negative_linestyle"] == "solid"
    finally:
        matplotlib.rcParams.update(original_rcparams)


def test_show_plot_puts_legend_on_axes_with_labels():
    """The legend used to go on the last axes, where it was empty if only the first had labels."""
    fig, ax = plt.subplots(1, 3)
    x = np.linspace(0, 1, 100)
    for a in ax[:2]:
        a.plot(x, x, label="a")
        a.plot(x, x**2, label="b")
    user_legend = ax[1].legend(title="mine")
    ax[2].plot(x, x)
    p.show_plot(show=False)

    assert [text.get_text() for text in ax[0].get_legend().get_texts()] == ["a", "b"]
    assert ax[1].get_legend() is user_legend
    assert ax[2].get_legend() is None
    plt.close(fig)


def test_show_plot_prefers_current_axes_for_legend():
    fig, ax = plt.subplots(1, 2)
    x = np.linspace(0, 1, 100)
    for a in ax:
        a.plot(x, x, label="a")
        a.plot(x, x**2, label="b")
    p.show_plot(show=False)

    assert ax[0].get_legend() is None
    assert len(ax[1].get_legend().get_texts()) == 2
    plt.close(fig)


def test_contour_with_levels_as_positional_argument():
    """This call signature is in the error message for bad signatures, but used to raise that error."""
    fig = plt.figure()
    X, Y = np.meshgrid(np.linspace(0, 1, 10), np.linspace(0, 1, 10))
    cont = p.contour(X, Y, X + Y, [0.5, 1, 1.5])[0]
    assert list(cont.levels) == [0.5, 1, 1.5]
    plt.close(fig)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_plot_smooth_with_few_points(n):
    fig = plt.figure()
    x = np.linspace(0, 1, n)
    x_smooth, y_smooth = p.plot_smooth(x, x**2)
    assert y_smooth[-1] == pytest.approx(1)
    if n >= 3:  # The parabola goes through (0.5, 0.25)
        assert np.interp(0.5, x_smooth, y_smooth) == pytest.approx(0.25, abs=0.02)
    plt.close(fig)


@pytest.mark.parametrize("argument", ["ext", "bbox", "check_finite"])
def test_spline_deprecated_arguments(argument):
    from aerosandbox.tools.pretty_plots.utilities.natural_univariate_spline import (
        NaturalUnivariateSpline,
    )

    x = np.linspace(0, 1, 10)
    with pytest.warns(DeprecationWarning, match=argument) as record:
        NaturalUnivariateSpline(x, x**2, **{argument: 0})
    assert record[0].filename == __file__  # Python only shows it if it is in user code


if __name__ == "__main__":
    pytest.main([__file__])
