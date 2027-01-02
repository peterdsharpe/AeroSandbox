"""The one place where AeroSandbox's drawings set their Matplotlib style, and put the user's settings back after."""

import contextlib
import sys
import threading
from collections.abc import Generator

_lock = threading.RLock()  # rcParams are one for the process: one drawing at a time, so none restores another's


@contextlib.contextmanager
def _drawing_style() -> Generator[None]:
    """
    Draw in AeroSandbox's style, and leave the user's Matplotlib settings as they were; as a `with` block or a decorator.

    The style is that of `aerosandbox.tools.pretty_plots.set_style()`, which importing `pretty_plots` applies. So a user
    who imported `pretty_plots` draws with their own settings (the style, and what they changed since), as in 4.x;
    otherwise, in the style.

    What Matplotlib reads later, at `plt.show()` or `savefig()`, is fixed here for the figures that the drawing made:
    the ticks, which are made as drawn, copy their first (made here) and are spaced by its size of labels, and each
    text keeps the font that it has now, not the first of the user's list of fonts. Dpi and colors are read as the
    figure is made. What the user adds to such a figure afterwards follows their settings, and an axes that the user
    gives keeps its own look.

    Drawings wait for one another, also in other threads, and for a window that `plt.show()` holds open in one.
    """
    import matplotlib as mpl
    from matplotlib import font_manager
    from matplotlib._pylab_helpers import Gcf  # pyplot's figures
    from matplotlib.text import Text

    from aerosandbox.tools._pretty_plots import _style

    def figures() -> set:
        return {manager.canvas.figure for manager in Gcf.get_all_fig_managers()}

    with _lock, mpl.rc_context():
        if "aerosandbox.tools.pretty_plots" not in sys.modules:  # The user has not set the style of their own
            mpl.rcParams.update(_style())
        before = figures()
        try:
            yield
        finally:
            for figure in figures() - before:
                for ax in figure.axes:
                    for axis in (ax.xaxis, ax.yaxis, getattr(ax, "zaxis", None)):
                        if axis is not None:  # Its size of labels, by which Matplotlib also spaces the ticks as drawn
                            for which, ticks in (("major", axis.get_major_ticks(1)), ("minor", axis.get_minor_ticks(1))):
                                axis.set_tick_params(which=which, labelsize=ticks[0].label1.get_fontsize())
                for text in figure.findobj(Text):
                    font = font_manager.findfont(text.get_fontproperties())
                    text.set_fontfamily(font_manager.FontProperties(fname=font).get_name())
