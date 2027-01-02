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
    text keeps the fonts of its family as they are now, not the user's list of fonts. Dpi and colors are read as the
    figure is made. What the user adds to such a figure afterwards follows their settings, and an axes that the user
    gives keeps its own look.

    Drawings wait for one another, also in other threads, and for a window that `plt.show()` holds open in one.
    """
    import matplotlib as mpl
    from matplotlib._pylab_helpers import Gcf  # pyplot's figures
    from matplotlib.artist import Artist
    from matplotlib.axis import Axis
    from matplotlib.text import Text

    from aerosandbox.tools._pretty_plots import _STYLE

    def figures() -> set:
        return {manager.canvas.figure for manager in Gcf.get_all_fig_managers()}

    def pin(artist: Artist) -> None:
        """Fix what Matplotlib reads as it draws: the size of tick labels, and the fonts of generic families."""
        if isinstance(artist, Axis):  # Its ticks, made as drawn, copy its first (not made here by `get_children()`)
            for which, ticks in (("major", artist.get_major_ticks(1)), ("minor", artist.get_minor_ticks(1))):
                artist.set_tick_params(which=which, labelsize=ticks[0].label1.get_fontsize())
            children = [artist.label, artist.offsetText, *artist.majorTicks[:1], *artist.minorTicks[:1]]
        else:
            children = artist.get_children()
        if isinstance(artist, Text):
            artist.set_fontfamily([
                name
                for family in artist.get_fontfamily()
                for name in fonts.get(family, [family])  # The list of a generic family, as it is now
            ])
        for child in children:
            pin(child)

    with _lock, mpl.rc_context():
        if "aerosandbox.tools.pretty_plots" not in sys.modules:  # The user has not set the style of their own
            mpl.rcParams.update(_STYLE)
        before = figures()
        try:
            yield
        finally:
            fonts = {
                "serif": mpl.rcParams["font.serif"],
                "sans-serif": mpl.rcParams["font.sans-serif"],
                "cursive": mpl.rcParams["font.cursive"],
                "fantasy": mpl.rcParams["font.fantasy"],
                "monospace": mpl.rcParams["font.monospace"],
            }
            for figure in figures() - before:
                pin(figure)
