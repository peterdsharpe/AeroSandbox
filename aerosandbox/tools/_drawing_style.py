"""The one place where AeroSandbox's drawings set their Matplotlib style, and put the user's settings back after."""

import contextlib
import sys
import threading
from collections.abc import Generator

_PRETTY_PLOTS = "aerosandbox.tools.pretty_plots"
_lock = threading.RLock()  # rcParams are one for the process: one drawing at a time, so none restores another's


@contextlib.contextmanager
def _drawing_style() -> Generator[None]:
    """
    Draw in AeroSandbox's style, and leave the user's Matplotlib settings as they were; as a `with` block or a decorator.

    The style is that of 4.x: `aerosandbox.tools.pretty_plots.set_style()`, which importing `pretty_plots` applies. So
    a user who imported `pretty_plots` draws with their own settings (the style, and what they changed since), as in
    4.x; otherwise, in the style. The import here does not count as the user's: when `pretty_plots` was not imported
    before, it is dropped from `sys.modules` after, so that the user's own import, even later, still sets the style.

    What Matplotlib reads later, at `plt.show()` or `savefig()`, is fixed here for the figures that the drawing made:
    the ticks, which are made as drawn, copy their first (made here); dpi, fonts and colors are read as the figure is
    made. An axes that the user gives keeps its own look.
    """
    import matplotlib as mpl
    from matplotlib._pylab_helpers import Gcf  # pyplot's figures

    def figures() -> set:
        return {manager.canvas.figure for manager in Gcf.get_all_fig_managers()}

    with _lock, mpl.rc_context():
        imported = _PRETTY_PLOTS in sys.modules
        before = figures()
        try:
            import aerosandbox.tools.pretty_plots  # noqa: F401  # Sets the style, if it was not imported before

            yield
        finally:
            for figure in figures() - before:
                for ax in figure.axes:
                    for axis in (ax.xaxis, ax.yaxis, getattr(ax, "zaxis", None)):
                        if axis is not None:
                            axis.get_major_ticks(1)
                            axis.get_minor_ticks(1)
            if not imported:
                import aerosandbox.tools

                sys.modules.pop(_PRETTY_PLOTS, None)
                vars(aerosandbox.tools).pop("pretty_plots", None)
