"""Shared setup for the figures of the guides and examples.

Import this in a hidden code cell at the top of a page (`docs/build.py` puts this folder on the path):

    #| include: false
    import _common

It gives all pages one visual identity (a single palette + Matplotlib
house style) and one place to put shared constants and the canonical demo case,
so multiple pages can replot the *same* result from different angles.

Readers copy the code that they see, and don't have this file. So a cell with
visible (or folded) code must not use it: write "C0", "C1", ... for the colors of
SERIES, and `ax.text()` for a label. Only cells with `echo: false` may use the
functions below.

Design follows Tufte: white background, faint gridlines, no chartjunk, gray for
context, and saturated color spent only on the mark the eye should land on.
"""

from __future__ import annotations

import contextlib
import io
import re
import types
from pathlib import Path

import aerosandbox
import matplotlib as mpl
import matplotlib.pyplot as plt  # noqa: F401  (re-exported for convenience in cells)
import numpy as np  # noqa: F401  (re-exported for convenience in cells)
from matplotlib.patheffects import withStroke

# If the project uses JAX and you want deterministic float64 CPU renders, enable:
# import os
# os.environ.setdefault("JAX_PLATFORMS", "cpu")
# import jax
# jax.config.update("jax_enable_x64", True)

# AeroSandbox's plotting tools set a theme of their own when they are first imported. Do that here, where the theme is
# thrown away. Otherwise, it would replace the style below in the middle of a chapter.
with plt.rc_context():
    import aerosandbox.tools.pretty_plots  # noqa: F401

# --- Palette -----------------------------------------------------------------
# A categorical palette with enough contrast to be colorblind-legible. Slot
# order is a CONVENTION you reuse across pages (e.g. SERIES[0] = "our method",
# SERIES[1] = "baseline") so the same color means the same thing everywhere.
SERIES = [
    "#2a78d6",  # blue
    "#1baf7a",  # green
    "#eda100",  # amber
    "#d65a2a",  # orange-red
    "#8250c4",  # purple
    "#c0392b",  # brick
]

# Context colors — gray does the heavy lifting so color can mean "look here".
TEXT_PRIMARY = "#222222"
TEXT_SECONDARY = "#6b6b6b"
GRID = "#d9d9d9"

# --- House style -------------------------------------------------------------
mpl.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": TEXT_SECONDARY,
        "axes.prop_cycle": mpl.cycler(color=SERIES),  # so "C0", "C1", ... are these
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,  # gridlines behind the data
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,  # despine: kill the box
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",  # left-aligned titles read as topic sentences
        "axes.labelsize": 10,
        "axes.labelcolor": TEXT_PRIMARY,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "text.color": TEXT_PRIMARY,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,  # prefer direct labels over a legend box
        "font.size": 10,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def label_line(ax, x, y, text, color, dx=0.0, dy=0.0, **kwargs):
    """Direct-label a line at its end (Tufte) instead of using a legend.

    Place near the last plotted point so the eye never trips to a key.
    """
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(x + dx, y + dy),
        color=color,
        va="center",
        fontweight="bold",
        fontsize=9,
        **kwargs,
    )


def annotate_event(ax, x, text, color=TEXT_SECONDARY):
    """Draw a labelled vertical reference line so a figure carries its own story."""
    ax.axvline(x, color=color, linewidth=0.8, linestyle="--", zorder=0)
    ax.text(
        x,
        ax.get_ylim()[1],
        f" {text}",
        color=color,
        va="top",
        ha="left",
        fontsize=8,
        rotation=0,
    )


# --- Worked examples ---------------------------------------------------------
# From the installed package, so that a page shows and runs what its readers get
EXAMPLES = Path(aerosandbox.__file__).parent / ".agents/skills/aerosandbox/examples"


def show_script(script):
    """Print one of the example scripts as Markdown, for a cell with `output: asis`."""
    code = (EXAMPLES / script).read_text().rstrip()
    print(f'::: {{.script}}\n\n```{{.python filename="{script}"}}\n{code}\n```\n\n:::')


def run_example(script, **inputs):
    """Run one of the example scripts, which ship with AeroSandbox's agent skill.

    Keyword arguments replace inputs at the top of the script, such as `tip_twist=-3`.
    Returns the script's variables, and the text that it prints.
    """
    code = (EXAMPLES / script).read_text()
    for name, value in inputs.items():
        code, found = re.subn(
            rf"^{name} = [^#\n]*",
            f"{name} = {value}  ",
            code,
            count=1,
            flags=re.MULTILINE,
        )
        assert found, f"{script} has no input named {name}"
    variables = {"__name__": "example"}
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        exec(compile(code, script, "exec"), variables)
    return types.SimpleNamespace(**variables), printed.getvalue()


def solve_ahead(page, replace=None):
    """Run the visible cells of a page up to its first solution, `sol`, and return their variables.

    For a page that opens with the result of code further down. Folded cells (plots) are left out. `replace` is a
    dictionary of texts to change in the code, to solve a variant of the model.
    """
    text = Path(page).read_text()
    variables = {}
    for code in re.findall(r"^```\{python\}\n(.*?)^```", text, flags=re.DOTALL | re.MULTILINE):
        if re.search(r"^#\| (echo|include): false|^#\| code-fold: true", code, flags=re.MULTILINE):
            continue
        for old, new in (replace or {}).items():
            code = code.replace(old, new)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(code, variables)
        if "sol" in variables:
            return variables
    raise ValueError(f"{page} has no cell that makes `sol`")


def draw_half_airplane(ax, airplane):
    """Draw the right half of an airplane, seen from above, with the nose to the left."""
    style = dict(facecolor="#ececec", edgecolor=TEXT_SECONDARY, linewidth=1)
    for fuselage in airplane.fuselages:
        outline = [(xsec.xyz_c[0], xsec.width / 2) for xsec in fuselage.xsecs]
        ax.add_patch(
            plt.Polygon([(outline[0][0], 0), *outline, (outline[-1][0], 0)], **style)
        )
    for wing in airplane.wings:
        leading = [(xsec.xyz_le[0], xsec.xyz_le[1]) for xsec in wing.xsecs]
        trailing = [
            (xsec.xyz_le[0] + xsec.chord, xsec.xyz_le[1]) for xsec in wing.xsecs
        ]
        ax.add_patch(plt.Polygon(leading + trailing[::-1], **style))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_ylim(bottom=0)
    ax.grid(False)
    ax.set_xlabel("Distance behind the leading edge of the wing root [m]")
    ax.set_ylabel("Distance from the\ncenterline [m]")


def mark_point(ax, x, text, color, side, offset=(10, 14)):
    """Mark a position along the centerline, with its label to the left or the right."""
    ax.plot(x, 0, "o", color=color, markersize=9, clip_on=False, zorder=5)
    ax.annotate(
        text,
        xy=(x, 0),
        xytext=(-offset[0] if side == "left" else offset[0], offset[1]),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="-", color=color) if offset[1] > 30 else None,
        ha="right" if side == "left" else "left",
        color=color,
        fontweight="bold",
        path_effects=[withStroke(linewidth=3, foreground="white")],
        zorder=6,
    )
