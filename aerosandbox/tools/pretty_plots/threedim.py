import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.axes3d import Axes3D
import aerosandbox.numpy as np
from aerosandbox._renamed import module_getattr
from typing import Any, Literal, TypeGuard, overload

_preset_view_angles = {
    # Given in the form:
    #   * key is the view name
    #   * value is a tuple of three floats: (elev, azim, roll)
    "XY": (90, -90, 0),
    "XZ": (0, -90, 0),
    "YZ": (0, 0, 0),
    "-XY": (-90, 90, 0),
    "-XZ": (0, 90, 0),
    "-YZ": (0, 180, 0),
    "left_isometric": (np.arctan2d(1, 2**0.5), -135, 0),
    "right_isometric": (np.arctan2d(1, 2**0.5), 135, 0),
}
_preset_view_angles["front"] = _preset_view_angles["-YZ"]
_preset_view_angles["top"] = _preset_view_angles["XY"]
_preset_view_angles["side"] = _preset_view_angles["XZ"]


@overload
def figure3d(
    nrows: Literal[1] = ...,
    ncols: Literal[1] = ...,
    orthographic: bool = ...,
    box_aspect: tuple[float, float, float] | None = ...,
    adjust_colors: bool = ...,
    computed_zorder: bool = ...,
    ax_kwargs: dict | None = ...,
    *,
    squeeze: Literal[True] = ...,
    **fig_kwargs: Any,
) -> tuple[Figure, Axes3D]: ...


@overload
def figure3d(  # Several axes, or `squeeze=False`: an array of them, as `plt.subplots()`
    nrows: int = ...,
    ncols: int = ...,
    orthographic: bool = ...,
    box_aspect: tuple[float, float, float] | None = ...,
    adjust_colors: bool = ...,
    computed_zorder: bool = ...,
    ax_kwargs: dict | None = ...,
    **fig_kwargs: Any,
) -> tuple[Figure, Any]: ...


def figure3d(
    nrows: int = 1,
    ncols: int = 1,
    orthographic: bool = True,
    box_aspect: tuple[float, float, float] | None = None,
    adjust_colors: bool = True,
    computed_zorder: bool = True,
    ax_kwargs: dict | None = None,
    **fig_kwargs,
) -> tuple[Figure, Any]:
    """
    Create a new 3D figure. Args and kwargs are passed into matplotlib.pyplot.figure().

    Parameters
    ----------
    nrows : int
        The number of rows of subplots.
    ncols : int
        The number of columns of subplots.
    orthographic : bool
        Whether to use an orthographic (rather than perspective) projection.
    box_aspect : tuple[float, float, float] | None
        If given, the aspect ratio of the axes' bounding box.
    adjust_colors : bool
        Whether to adjust the axes' background colors (moving them onto the panes).
    computed_zorder : bool
        Whether matplotlib should compute the z-order of artists automatically.
    ax_kwargs : dict | None
        Additional keyword arguments to use when creating each 3D axis.
    **fig_kwargs
        Additional keyword arguments passed on to figure creation.

    Returns
    -------
    tuple[matplotlib.figure.Figure, mpl_toolkits.mplot3d.axes3d.Axes3D]
        A tuple of (fig, ax). For several subplots (or `squeeze=False`), `ax` is a NumPy array of
        3D axes, as with `plt.subplots()`.
    """
    ### Set defaults
    if ax_kwargs is None:
        ax_kwargs = {}

    ### Collect the keyword arguments to be used for each 3D axis
    default_axes_kwargs = dict(
        projection="3d",
        proj_type="ortho" if orthographic else "persp",
        box_aspect=box_aspect,
        computed_zorder=computed_zorder,
    )
    axes_kwargs = {  # Overwrite any of the computed kwargs with user-provided ones, where applicable.
        **default_axes_kwargs,
        **ax_kwargs,
    }

    ### Generate the 3D axis (or axes)
    fig, ax = plt.subplots(
        nrows=nrows, ncols=ncols, subplot_kw=axes_kwargs, **fig_kwargs
    )

    if adjust_colors:
        try:
            axs = ax.flatten()
        except AttributeError:
            axs = [ax]

        for a in axs:
            pane_color = a.get_facecolor()
            a.set_facecolor((0, 0, 0, 0))  # Set transparent

            a.xaxis.pane.set_facecolor(pane_color)
            a.xaxis.pane.set_alpha(1)
            a.yaxis.pane.set_facecolor(pane_color)
            a.yaxis.pane.set_alpha(1)
            a.zaxis.pane.set_facecolor(pane_color)
            a.zaxis.pane.set_alpha(1)

    return fig, ax


@overload
def ax_is_3d(ax: Axes) -> TypeGuard[Axes3D]: ...


@overload
def ax_is_3d(ax: None = None) -> bool: ...  # Checks the current axes


def ax_is_3d(ax: Axes | None = None) -> bool:
    """
    Determine if a Matplotlib axis object is 3D or not.

    Parameters
    ----------
    ax : matplotlib.axes.Axes | None
        The axis object. If not given, uses the current active axes.

    Returns
    -------
    bool
        A boolean of whether the axis is 3D or not.
    """
    if ax is None:
        ax = plt.gca()

    return hasattr(ax, "zaxis")


def set_preset_3d_view_angle(
    preset_view: Literal[
        "XY",
        "XZ",
        "YZ",
        "-XY",
        "-XZ",
        "-YZ",
        "left_isometric",
        "right_isometric",
        "front",
        "top",
        "side",
    ],
) -> None:
    """
    Set the view angle of the current 3D axes to a named preset.

    Parameters
    ----------
    preset_view : str
        The name of the preset view to use. One of: "XY", "XZ", "YZ", "-XY", "-XZ", "-YZ",
        "left_isometric", "right_isometric", "front", "top", or "side".

    Returns
    -------
    None
    """
    ax = plt.gca()

    if not ax_is_3d(ax):
        raise Exception("Can't set a 3D view angle on a non-3D plot!")

    try:
        elev, azim, roll = _preset_view_angles[preset_view]
    except KeyError:
        raise ValueError(
            f"Input '{preset_view}' is not a valid preset view. Valid presets are:\n"
            + "\n".join([f"  * '{k}'" for k in _preset_view_angles.keys()])
        )

    if roll == 0:
        # This is to maintain back-compatibility to older Matplotlib versions.
        # Older versions of Matplotlib (roughly, <=3.4.0) didn't support the `roll` kwarg.
        # Hence, if we don't need to edit the roll, we don't - this extends back-compatibility.
        ax.view_init(
            elev=elev,
            azim=azim,
        )
    else:
        ax.view_init(elev=elev, azim=azim, roll=roll)


__getattr__ = module_getattr(
    globals(), {"preset_view_angles": f"{__name__}._preset_view_angles"}
)


if __name__ == "__main__":
    import aerosandbox.numpy as np
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    t = np.linspace(0, 1, 100)

    x = np.sin(4 * 2 * np.pi * t)
    y = t**2
    z = 5 * t

    fig, ax = p.figure3d()
    p.set_preset_3d_view_angle("left_isometric")

    ax.plot(x, y, z, "-")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

    p.equal()
    p.show_plot()
