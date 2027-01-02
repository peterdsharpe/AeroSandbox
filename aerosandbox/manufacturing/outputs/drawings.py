"""
Drawing sheets of an airplane: paper sheets with a title block, views at drafting scales, a multi-page PDF package, and
the dimensioned three-view.

Everything on a sheet is drawn in mm on the paper: a sheet's Matplotlib axes span the whole figure, with one data unit
per mm, so that a view at 1:1 prints exactly (100 mm of a part is 100 mm on paper). The look, as Peter approved it
(2026-12-28, 2026-12-29): dimensions in mm or m (chosen by the airplane's size), angles in degrees, third-angle
projection, US Letter and Tabloid paper (A4 and A3 as options), monospaced lettering, black outlines, gray dimensions,
and light colors and patterns that tell the kinds of parts and their materials apart. `DrawingStyle` holds those
choices: units, colors, patterns and line widths.

The three-view follows third-angle projection (ASME Y14.3): the front view (the airplane seen from ahead, its right
wing on the sheet's left) is the principal view; the top view (seen from above) is above it, nose down; the right-side
view (seen from the right of the front view, which is the airplane's left side) is to its right, nose left.

Experimental: its names, arguments and results may change in any 5.x release.
"""

from __future__ import annotations

import datetime
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Mapping, Protocol, Sequence

import numpy as onp

from aerosandbox._files import _to_write
from aerosandbox.geometry._common import numbers_only

if TYPE_CHECKING:
    from collections.abc import Callable

    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from aerosandbox.geometry.airplane import Airplane
    from aerosandbox.geometry.fuselage import Fuselage
    from aerosandbox.geometry.parts import Volume
    from aerosandbox.geometry.wing import Wing
    from aerosandbox.performance.operating_point import OperatingPoint
    from aerosandbox.weights.mass_properties import MassProperties

_MM_PER_INCH = 25.4
PAPER_SIZES: dict[str, tuple[float, float]] = {  # (long side, short side) [mm]
    "letter": (279.4, 215.9),
    "tabloid": (431.8, 279.4),
    "a4": (297.0, 210.0),
    "a3": (420.0, 297.0),
}
_Paper = Literal["letter", "tabloid", "a4", "a3"]  # The keys of `PAPER_SIZES` (also in capitals)
SCALES: tuple[float, ...] = (1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000)
"""Drafting scales 1:n (ISO 5455's, with 2.5, 25, 250 and 2500); a three-view goes on to 1:20000, 1:50000, ... to fit."""
_FONT_SIZE = 7.0  # [pt]
_LINE = _FONT_SIZE * 1.35 / 72 * _MM_PER_INCH  # Height of a line of text [mm]
_CHAR = _FONT_SIZE * 0.6 / 72 * _MM_PER_INCH  # Width of a character of a monospaced font [mm]
_INK = "black"
_DIM = "0.45"  # Dimensions, extension lines and other context: gray
_HIDDEN = (0, (4, 2))  # Dashes [line widths] of hidden lines, and of what is behind or used later
_CENTER = (0, (8, 2, 1, 2))  # Of center lines (dash-dot)
_ARROW = (2.5, 0.45)  # Arrowhead length and half-width [mm]
_GAP = 1.0  # Between an outline and its extension line [mm]
_EXTENSION = 0.5  # The zorder of extension lines: under every face and outline that a sheet draws
_Point = Sequence[float] | onp.ndarray  # A sheet point [mm]


# Colors of Paul Tol's schemes (personal.sron.nl/~pault), light ones that colorblind readers tell apart, made for fills
# under black text. The kinds a design uses most have fixed colors; any other kind gets one of the rest by its name.
_HASHED = ("#AAAA00", "#FFCCCC", "#EEEEBB", "#CCEEFF")  # Tol's light olive, pale red, yellow and cyan: no kind's
_JIG_KINDS = ("rail", "cradle", "incidence_gauge", "web_square", "rest", "dihedral_gauge", "tip_stand", "fit_coupon")
_KIND_COLORS: dict[str, str | None] = {
    "wing": "#BBCCEE",  # Tol's pale blue: the outer surfaces of the three-view, large areas
    "fuselage": "#DDDDDD",  # Pale gray
    "control_surface": "#FFAABB",  # Pink: a control surface's area, aft of its hinge
    "rib": "#EEDD88",  # Light yellow
    "spar_cap": "#77AADD",  # Light blue
    "shear_web": "#EE8866",  # Orange
    "skin": "#99DDFF",  # Light cyan
    "film": "#DDDDDD",  # Pale gray
    "leading_edge": "#BBCC33",  # Pear: the edge stock
    "trailing_edge": "#BBCC33",
    "spar": "#44BB99",  # Mint: spars, and the spars at a hinge
    "hinge_spar": "#44BB99",
    **{kind: "#CCDDAA" for kind in _JIG_KINDS},  # Tol's pale green: the jigs
}
"""The fill of each kind of part (`Volume.group`; "wing", "fuselage" and "control_surface" for the outer surfaces)."""
_PATTERNS: dict[str, str | None] = {"wood": "///", "metal": "\\\\\\", "composite": "xxx", "foam": "...", "plastic": None,
                                    "film": None}
"""
The hatch of each material family (`Stock.family`), as Matplotlib's hatches; None: plain. Wood at 45 degrees (ISO
128-50's general hatch), metal at 135 degrees, composites crossed, foam dotted.
"""
_LINE_WIDTHS: dict[str, float] = {"heavy": 0.5, "outline": 0.35, "thin": 0.18, "fine": 0.1}
"""Line widths [mm], in ISO 128-20's series (2:1 between thick and thin); see `DrawingStyle`."""
_UNITS = ("auto", "mm", "m")
_AUTO_LIMIT = 2.0  # [m] The longest extent of an airplane drawn in mm; above it, in m (Peter, 2026-12-29)


@dataclass
class DrawingStyle:
    """
    How drawings look: their units, the colors of the kinds of parts, the patterns of their materials, and the line
    widths. Give it to `DrawingPackage(style=...)`, so that every sheet of the package agrees, or to a `Sheet` or a
    `ThreeView` drawn alone. Each dict holds only what changes from the defaults (`KIND_COLORS`, `PATTERNS`,
    `LINE_WIDTHS`). For a rule that a dict cannot say, subclass it and override `color()`, `pattern()` or
    `material()`: every sheet asks these.

    Units: "mm" or "m" on every sheet, or "auto" (the default): each sheet by its own subject (`for_size()`), mm if it
    is 2 m or less at its longest, else m: a three-view by the airplane (`resolved()`), a rib sheet by its largest
    part, a section by its chord; a table's columns each by their own values. Lengths are written to 0.1 mm or to
    0.001 m (1 mm: finer than one builds an airplane of over 2 m to), thicknesses to 0.01 mm (0.01 mm or 0.00001 m). Angles are in degrees and masses in g, in either. Cut files and hot-wire files are machine
    files, and always in mm.

    Color: the kind of a part gives its fill (`Volume.group`, such as "rib" or "spar_cap"; "wing" and "fuselage" for
    the outer surfaces, "control_surface" for a control surface's area), the same in every view and on every sheet; a
    kind not in `KIND_COLORS` gets one of Tol's colors that no built-in kind has, by a hash of its name, the same on
    every run. Fills are light, under black outlines, and never the only cue: names, keys and patterns say it too. A
    stock's `color` (and a part's) is for CAD, not for drawings.

    Patterns: the material (`Stock.family`) gives a part's hatch, over its fill: in a section's cut faces, wood in ISO
    128-50's 45 degree hatch, metal at 135 degrees, composites cross-hatched, foam dotted, plastic and film plain; and
    on parts at 1:1, wood's grain as fine lines along it.

    `KIND_COLORS`, `PATTERNS` and `LINE_WIDTHS` hold the defaults; a subclass may set its own.

    Line widths [mm]: "heavy" (0.5) for the part a sheet is about (the airplane on the three-view, the wing's outline on
    its plan, a section's outline); "outline" (0.35) for other visible outlines (the jigs on the board plan, where
    heavier lines would blur their pockets at 1:1), the border and the title block; "thin" (0.18) for subcomponents
    (ribs in a plan, the cut parts of a section), parts at 1:1 (to cut or trace along), dimensions, extension lines and
    leaders, hidden lines (dashed) and center lines (dash-dot); "fine" (0.1) for hatches and grain.

    What is seen: where parts are drawn over one another (the three-view, a wing's plan, the building board), what
    each view shows is computed exactly, within 0.1 mm on the paper of the parts' polygon meshes, whatever their order:
    a stabilizer through a fuselage shows only outside it. By default, what other parts hide is drawn too, as thin
    dashed lines (ASME Y14.2), such as a wing's carry-through inside a fuselage; `hidden_lines=False` draws only what is
    seen. A `fill_opacity` below 1 draws the parts as translucent solids, each area in the one color of the parts there
    composited in depth order, so that what lies inside or behind shows through.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    units : str
        "auto", "mm" or "m".
    colors : dict
        Fills by kind or by a part's name (a name wins over its kind), such as `{"battery": "#ccbbee", "rib 3": "red"}`;
        None: no fill.
    patterns : dict
        Hatches by material family ("wood", "metal", "composite", "foam", "plastic", "film") or by a stock's name (a name wins),
        as Matplotlib's hatches ("///", "xx", ".."); None: plain.
    line_widths : dict
        Widths [mm] of "heavy", "outline", "thin" and "fine" lines.
    hidden_lines : bool
        Whether to draw what other parts hide, dashed (the default); False: only what is seen.
    fill_opacity : float
        The opacity of the parts' fills, in (0, 1]: 1 (the default), opaque; below, see-through.

    >>> import aerosandbox.manufacturing as mfg
    >>> style = mfg.DrawingStyle(units="m", colors={"battery": "#ccbbee"})
    >>> style.color("rib"), style.color("battery"), style.text(1.23456)
    ('#EEDD88', '#ccbbee', '1.235')
    """

    KIND_COLORS: ClassVar[Mapping[str, str | None]] = MappingProxyType(_KIND_COLORS)  # The defaults, read only
    PATTERNS: ClassVar[Mapping[str, str | None]] = MappingProxyType(_PATTERNS)
    LINE_WIDTHS: ClassVar[Mapping[str, float]] = MappingProxyType(_LINE_WIDTHS)

    units: Literal["auto", "mm", "m"] = "auto"
    colors: dict[str, str | None] = field(default_factory=dict)
    patterns: dict[str, str | None] = field(default_factory=dict)
    line_widths: dict[str, float] = field(default_factory=dict)
    hidden_lines: bool = True  # Hidden lines dashed by default (Peter, 2026-12-29)
    fill_opacity: float = 1.0

    def __post_init__(self) -> None:
        if self.units not in _UNITS:
            raise ValueError(f"`units` is one of {_UNITS}, not {self.units!r}.")
        if not 0 < self.fill_opacity <= 1:
            raise ValueError(f"`fill_opacity` is in (0, 1], not {self.fill_opacity!r}.")
        unknown = set(self.line_widths) - set(self.LINE_WIDTHS)
        if unknown:
            raise ValueError(f"`line_widths` has the keys {list(self.LINE_WIDTHS)}, not {sorted(unknown)}.")

    ##### Units

    @property
    def unit(self) -> Literal["mm", "m"]:
        """The unit of lengths: "mm" or "m" ("mm" while `units` is "auto" and not yet `resolved()`)."""
        return "m" if self.units == "m" else "mm"

    def units_for(self, airplane: "Airplane | None") -> Literal["mm", "m"]:
        """The units of this airplane's three-view: `units`, or for "auto", mm if its longest extent is 2 m or less."""
        return self.resolved(airplane).unit

    def for_size(self, longest: float) -> "DrawingStyle":
        """
        This style for a sheet whose subject is `longest` [m] at its longest: with `units` "auto", a copy in mm if that is
        2 m or less, else in m; with "mm" or "m", itself.
        """
        import copy

        if self.units != "auto":
            return self
        style = copy.copy(self)
        style.units = "mm" if float(longest) <= _AUTO_LIMIT else "m"
        return style

    def resolved(self, airplane: "Airplane | None") -> "DrawingStyle":
        """This style for a sheet of the whole airplane, such as its three-view: `for_size()` of its longest extent."""
        if self.units != "auto" or airplane is None:
            return self.for_size(0.0)
        skins = [s for wing in airplane.wings for s, _ in _wing_skins(wing)]
        skins += [_fuselage_skin(fuselage) for fuselage in airplane.fuselages]
        points = onp.concatenate([s.reshape(-1, 3) for s in skins]) if skins else onp.zeros((1, 3))
        return self.for_size(float(onp.ptp(points, axis=0).max()))

    def value(self, meters: float, fine: bool = False) -> float:
        """A length [m] in the drawing's unit, as written: to 0.1 mm or 0.001 m; `fine` (thicknesses): to 0.01 mm."""
        k, digits = (1.0, 5 if fine else 3) if self.unit == "m" else (1000.0, 2 if fine else 1)
        return round(float(meters) * k, digits) + 0.0

    def text(self, meters: float, fine: bool = False) -> str:
        """A length [m] as written on a sheet, in the drawing's unit (see `value()`), without the unit."""
        digits = (5 if fine else 3) if self.unit == "m" else (2 if fine else 1)
        return f"{self.value(meters, fine):.{digits}f}"

    ##### Colors, patterns, line widths

    def color(self, kind: str | None, name: str | None = None) -> str | None:
        """
        The fill of a part of this kind (and name): `colors` by its name, then by its kind, then `KIND_COLORS`, then a
        color by a hash of the kind's name (CRC-32: the same on every run), of colors that no built-in kind has; None for no
        kind, or no fill.
        """
        import zlib

        for key in (name, kind):
            if key is not None and key in self.colors:
                return self.colors[key]
        if kind is None:
            return None
        if kind in self.KIND_COLORS:
            return self.KIND_COLORS[kind]
        return _HASHED[zlib.crc32(kind.encode()) % len(_HASHED)]

    def material(self, stock: Any) -> str | None:
        """What a stock is made of, for its pattern: its `family` ("wood", "metal", ...); None without one."""
        return None if stock is None else getattr(stock, "family", None)

    def pattern(self, stock: Any) -> str | None:
        """The hatch of a part of this stock: `patterns` by the stock's name, then by its material family; None: plain."""
        if stock is None:
            return None
        if stock.name in self.patterns:
            return self.patterns[stock.name]
        family = self.material(stock)
        return self.patterns.get(family, self.PATTERNS.get(family)) if family is not None else None

    def lw(self, which: Literal["heavy", "outline", "thin", "fine"]) -> float:
        """A line width [pt], for Matplotlib, of the widths [mm] in `line_widths`."""
        return {**self.LINE_WIDTHS, **self.line_widths}[which] * 72 / _MM_PER_INCH


def _scale_text(n: float) -> str:
    """The name of the drafting scale 1:n, as "1:2.5"."""
    return f"1:{n:g}"


def _monospace_font() -> str:
    """The first monospaced font installed, out of those like Feather's sheet (JetBrains Mono)."""
    import matplotlib.font_manager as fm

    installed = {f.name for f in fm.fontManager.ttflist}
    for name in ["JetBrains Mono", "DejaVu Sans Mono"]:
        if name in installed:
            return name
    return "monospace"


def _git_hash() -> str:
    """
    The short hash of the git commit of the working directory (the folder the script runs in), with "-dirty" if its
    tracked files have changes; "" if that folder is not in a git repository.
    """
    try:
        run = lambda *args: subprocess.run(  # noqa: E731
            ["git", *args], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
        dirty = run("status", "--porcelain", "--untracked-files=no")
        return run("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return ""


class _Pending(str):
    """A sheet's design id until its git hash is known: "" (no DESIGN field) to whoever reads it before."""


def _git_hash_later() -> Callable[[], str]:
    """
    `_git_hash()`, started now in a thread, so that a sheet draws while git runs (on a slow disk, as long as the
    drawing); the function returned waits for its answer.
    """
    import threading

    found: list[str] = []
    thread = threading.Thread(target=lambda: found.append(_git_hash()), daemon=True)
    thread.start()

    def wait() -> str:
        thread.join()
        return found[0] if found else ""

    return wait


def _software() -> str:
    """
    The title block's SOFTWARE field: "AeroSandbox 5.0.0", or for a development version (such as 5.0.0.dev0)
    "AeroSandbox 5.0 (development)". The version is `aerosandbox.__version__`; where that is not known (AeroSandbox run
    from its source folder, not installed), the one in the source folder's pyproject.toml.
    """
    import re

    import aerosandbox

    version = str(aerosandbox.__version__)
    if version == "unknown":
        try:
            import tomllib

            with open(Path(aerosandbox.__file__).parents[1] / "pyproject.toml", "rb") as file:
                version = str(tomllib.load(file)["project"]["version"])
        except (OSError, KeyError, ValueError):
            return "AeroSandbox (version unknown)"
    found = re.match(r"(\d+)\.(\d+)", version)
    if found is not None and "dev" in version:
        return f"AeroSandbox {found[1]}.{found[2]} (development)"
    return f"AeroSandbox {version}"


def _numbers(value: Any, what: str, ndim: int) -> onp.ndarray:
    """
    `value` as a NumPy array of floats with `ndim` axes; the error of `numbers_only()` if it holds optimization
    variables, tensors, or a batch of airplanes.
    """
    numbers_only(value, f"A drawing of {what}")
    array = onp.asarray(value, dtype=float)
    if array.ndim > ndim:
        numbers_only(value, f"A drawing of {what}", batch_shape=array.shape[: array.ndim - ndim])
    if array.ndim != ndim:
        raise ValueError(f"A drawing of {what} needs {ndim} axes, not the shape {array.shape}.")
    return array


@dataclass
class Dimension:
    """
    One dimension of a drawing, as data: what the drawing says, so that tests compare numbers, not pixels.

    `value` is in `unit` ("mm", "deg" or "% MAC"), as written on the sheet (to its rounding); `measures` names the
    geometry it measures; `view` is where it is drawn ("top", "front", "side", or "table" for the data table).

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    name: str
    value: float
    unit: str
    measures: str
    view: str


@dataclass
class TitleBlock:
    """
    The fields of a sheet's title block. `design_id` is by default the git hash of the folder the script runs in (see
    `_git_hash()`), shown only when that folder is in a git repository.

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    name: str = "Airplane"
    title: str = ""
    design_id: str = field(default_factory=_git_hash)
    sheet: int = 1
    of: int = 1
    scale: str = "as noted"
    units: str = "mm, angles in degrees"
    date: str = field(default_factory=lambda: datetime.date.today().isoformat())
    software: str = ""

    def __post_init__(self) -> None:
        if not self.software:
            self.software = _software()

    @property
    def size(self) -> tuple[float, float]:
        """Width and height [mm]."""
        return 120.0, 4 * 6.0

    def rows(self) -> list[tuple[str, str]]:
        """The block's rows, each a (left, right) pair of texts."""
        return [
            (self.name, f"SHEET {self.sheet} OF {self.of}"),
            (self.title, f"SCALE {self.scale}"),
            (f"UNITS {self.units}", self.date),
            (f"DESIGN {self.design_id}" if self.design_id else "", self.software),
        ]


class View:
    """
    A projection of airplane axes [m] onto a sheet [mm] at the drafting scale 1:`scale`: a point p goes to
    `origin + 1000 / scale * (right @ p, up @ p)`. `toward` points from the airplane to the viewer, so that larger
    `toward @ p` is nearer.

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    def __init__(
        self,
        name: str,
        right: Sequence[float],
        up: Sequence[float],
        scale: float,
        origin: Sequence[float] = (0.0, 0.0),
    ):
        self.name = name
        self.right = onp.asarray(right, dtype=float)
        self.up = onp.asarray(up, dtype=float)
        self.toward = onp.cross(self.right, self.up)
        self.scale = float(scale)
        self.origin = onp.asarray(origin, dtype=float)
        self.dimensions: list[Dimension] = []

    @property
    def mm_per_m(self) -> float:
        """Millimeters on the sheet per meter of the airplane."""
        return 1000.0 / self.scale

    def __call__(self, xyz: Any) -> onp.ndarray:
        """Sheet points [mm] of points `xyz` [m], (..., 3) to (..., 2)."""
        xyz = onp.asarray(xyz, dtype=float)
        return self.origin + self.mm_per_m * onp.stack([xyz @ self.right, xyz @ self.up], axis=-1)


class Sheet:
    """
    One sheet of paper with a title block. Its axes `ax` span the figure, in mm on the paper, origin at the lower left
    corner, so that what a view draws at 1:1 prints at its size.

    `design_id` is the title block's DESIGN field; by default, the git hash of the folder the script runs in, shown
    only when that folder is in a git repository. `style` (a `DrawingStyle`) gives its units, line widths, colors and
    patterns: a package's sheets take the package's.

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    def __init__(
        self,
        paper: _Paper = "letter",
        orientation: Literal["landscape", "portrait"] = "landscape",
        margin: float = 10.0,
        title: str = "",
        scale: str = "as noted",
        design_id: str | None = None,
        style: DrawingStyle | None = None,
    ):
        import matplotlib.pyplot as plt

        if paper.lower() not in PAPER_SIZES:
            raise ValueError(f"`paper` is one of {list(PAPER_SIZES)}, not {paper!r}.")
        long, short = PAPER_SIZES[paper.lower()]
        self.paper = paper.lower()
        self.size = (long, short) if orientation == "landscape" else (short, long)  # [mm]
        self.margin = margin
        self.title = title
        self.scale = scale
        self.font = _monospace_font()
        self.fig: Figure = plt.figure(figsize=(self.size[0] / _MM_PER_INCH, self.size[1] / _MM_PER_INCH))
        self.ax: Axes = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, self.size[0])
        self.ax.set_ylim(0, self.size[1])
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.style = style if style is not None else DrawingStyle()
        units = f"{self.style.unit}, angles in degrees"  # A given `design_id`: no git run
        self._design_id_later = _git_hash_later() if design_id is None else None  # Read when the title block is drawn
        self.title_block = TitleBlock(title=title, scale=scale, units=units,
                                      design_id=_Pending() if design_id is None else design_id)
        self._title_block_artists: list[Artist] = []
        self.dimensions: list[Dimension] = []  # What a sheet source dimensioned on it, as data
        self._windows: list[tuple[float, ...]] = []  # A tiled drawing's windows (x0, x1, y0, y1) [mm] on it
        self.rectangle((margin, margin), (self.size[0] - margin, self.size[1] - margin), lw=self.lw("outline"))

    def lw(self, which: Literal["heavy", "outline", "thin", "fine"]) -> float:
        """A line width [pt] of this sheet's style (see `DrawingStyle`)."""
        return self.style.lw(which)

    @property
    def content(self) -> tuple[float, float, float, float]:
        """The area inside the border and above the title block's band: (left, bottom, right, top) [mm]."""
        m = self.margin + 4.0
        return m, self.margin + self.title_block.size[1] + 6.0, self.size[0] - m, self.size[1] - m

    ##### Drafting primitives, in sheet mm

    def text(self, xy: _Point, s: str, size: float = _FONT_SIZE, **kwargs: Any) -> Artist:
        kwargs = {"ha": "left", "va": "baseline", "color": _INK, "family": self.font, "zorder": 20, **kwargs}
        return self.ax.text(xy[0], xy[1], s, size=size, **kwargs)

    def line(self, points: Any, color: str = _INK, lw: float | None = None, zorder: float = 10, **kwargs: Any) -> None:
        """A polyline (n, 2) [mm]; `lw` [pt] by default the style's "outline"."""
        points = onp.asarray(points, dtype=float)
        lw = self.lw("outline") if lw is None else lw
        from matplotlib.lines import Line2D

        # Added as an artist: the axes' limits are the paper's, so they need not follow it (as `plot()` makes them)
        self.ax.add_artist(_exact(Line2D(points[:, 0], points[:, 1], color=color, lw=lw, zorder=zorder,
                                         solid_capstyle="round", **kwargs)))

    def rectangle(self, a: _Point, b: _Point, lw: float | None = None, **kwargs: Any) -> None:
        """A rectangle between corners [mm]; `lw` [pt] by default the style's "thin"."""
        (x0, y0), (x1, y1) = a, b
        self.line([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], lw=self.lw("thin") if lw is None else lw, **kwargs)

    def fill(self, polygon: Any, color: str | None, hatch: str | None = None, edge: str | None = None,
             lw: float | None = None, zorder: float = 5) -> Artist | None:
        """
        A filled polygon (n, 2) [mm]: `color` (None: no fill) with `hatch` over it in a darker shade of it, in the
        style's "fine" lines, and its outline in `edge` (None: none) of `lw` [pt] (default "thin"). Returns the patch,
        or None if it draws nothing.
        """
        import matplotlib
        import matplotlib.patches as mpatches

        if color is None and not hatch and edge is None:
            return None
        lw = self.lw("thin") if lw is None else lw
        polygon = onp.asarray(polygon, dtype=float)
        one = hatch and hasattr(mpatches.Patch, "set_hatchcolor") and hasattr(mpatches.Patch, "set_hatch_linewidth")
        patch = mpatches.Polygon(polygon, closed=True, fc=color or "none", ec=edge or "none",
                                 lw=lw if edge is not None else 0.0, zorder=zorder, **({"hatch": hatch} if one else {}))
        if one:
            patch.set_hatchcolor(_shade(color))
            patch.set_hatch_linewidth(self.lw("fine"))
        self.ax.add_artist(_exact(patch))  # Not `add_patch()`, which reads every point for the axes' limits
        if hatch and not one:  # Its own patch, the hatch in the edge color, which Matplotlib draws hatches in
            with matplotlib.rc_context({"hatch.linewidth": self.lw("fine")}):  # Read on making it (before 3.10: `_rc()`)
                over = mpatches.Polygon(polygon, closed=True, fc="none", ec=_shade(color), lw=0.0, hatch=hatch,
                                        zorder=zorder + 0.001)
            self.ax.add_artist(_exact(over))
        return patch

    def _arrowhead(self, tip: onp.ndarray, direction: onp.ndarray) -> None:
        """A filled arrowhead at `tip`, pointing along the unit vector `direction`."""
        import matplotlib.patches as mpatches

        normal = onp.array([-direction[1], direction[0]])
        base = tip - _ARROW[0] * direction
        self.ax.add_artist(
            mpatches.Polygon(
                onp.array([tip, base + _ARROW[1] * normal, base - _ARROW[1] * normal]), closed=True, fc=_DIM, ec="none",
                zorder=15,
            )
        )

    def dimension(
        self, a: _Point, b: _Point, at: float, label: str, along: Literal["x", "y"],
        outside: Literal["start", "end"] = "end",
    ) -> None:
        """
        A linear dimension between the sheet points `a` and `b` [mm], along sheet `x` or `y`, its dimension line at
        the sheet coordinate `at` (a y for one along x), extension lines from the points to it, and `label` on the
        line's far side from the points. When the label does not fit between the arrows, they point in from outside,
        and the label goes beyond the line's `outside` end (the end at larger sheet x or y, or the start); along y,
        it goes level beside the line instead.
        """
        k = 0 if along == "x" else 1  # The axis along the dimension
        a, b = onp.asarray(a, dtype=float), onp.asarray(b, dtype=float)
        if a[k] > b[k]:
            a, b = b, a
        ends = []
        for q in (a, b):
            end = q.copy()
            end[1 - k] = at
            ends.append(end)
            side = onp.sign(at - q[1 - k]) or 1.0
            start = q.copy()
            start[1 - k] += side * _GAP
            stop = end.copy()
            stop[1 - k] += side * 1.5
            if abs(at - q[1 - k]) > _GAP:  # Under the object's faces and outlines, which hide it where it crosses them
                self.line([start, stop], color=_DIM, lw=self.lw("thin"), zorder=_EXTENSION)
        length = ends[1][k] - ends[0][k]
        t = onp.eye(2)[k]
        inside = length > 2 * _ARROW[0] + 1.0
        if inside:
            self.line(ends, color=_DIM, lw=self.lw("thin"), zorder=14)
            self._arrowhead(ends[0], -t)
            self._arrowhead(ends[1], t)
        else:
            self.line([ends[0] - (_ARROW[0] + 2) * t, ends[1] + (_ARROW[0] + 2) * t], color=_DIM, lw=self.lw("thin"),
                      zorder=14)
            self._arrowhead(ends[0], t)
            self._arrowhead(ends[1], -t)
        # The label: centered over the line if it fits, otherwise beyond its right (upper) end
        middle = (ends[0] + ends[1]) / 2
        width = len(label) * _CHAR
        away = onp.sign(at - a[1 - k]) or 1.0  # Away from the points
        offset = onp.eye(2)[1 - k] * away * 0.8
        fits = width + 2 < length
        end = 1 if outside == "end" else 0
        anchor = middle + offset if fits else ends[end] + (2 * end - 1) * t * (_ARROW[0] + 3)
        ha = "center" if fits else ("left" if end else "right")
        if along == "x":
            self.text(anchor, label, ha=ha, va=("bottom" if away > 0 else "top") if fits else "center", color=_INK)
        elif fits:
            self.text(anchor, label, rotation=90, ha=ha, va="top" if away > 0 else "bottom", color=_INK,
                      rotation_mode="anchor")
        else:  # Level, beside the line's middle, on its far side
            self.text(middle + offset * 1.5, label, ha="left" if away > 0 else "right", va="center", color=_INK)

    def angle(
        self, vertex: _Point, radius: float, from_deg: float, to_deg: float, label: str,
        taken: list[tuple[float, float, float, float]] | None = None,
        lines: list[onp.ndarray] | None = None,
    ) -> None:
        """
        An angular dimension: a reference line and an arc of `radius` [mm] about `vertex`, between two directions.
        The label goes by the arc, at the first place clear of the boxes (x0, x1, y0, y1) [mm] in `taken` and of the
        points (n, 2) [mm] in `lines` (outlines, sampled densely); it adds its box to `taken` and its arc to `lines`.
        """
        vertex = onp.asarray(vertex, dtype=float)
        theta = onp.radians(onp.linspace(from_deg, to_deg, 41))
        points = vertex + radius * onp.stack([onp.cos(theta), onp.sin(theta)], axis=-1)
        self.line([vertex, vertex + (radius + 3) * onp.array([onp.cos(theta[0]), onp.sin(theta[0])])], color=_DIM,
                  lw=self.lw("thin"), zorder=14)
        self.line(points, color=_DIM, lw=self.lw("thin"), zorder=14)
        # The label: beside the arc's middle, then further out and up or down, until it is clear
        middle = (theta[0] + theta[-1]) / 2
        outward = onp.array([onp.cos(middle), onp.sin(middle)])
        width = len(label) * _CHAR
        points = onp.concatenate([*(lines or []), points]) if lines else points
        box = (0.0, 0.0, 0.0, 0.0)
        q = vertex
        for step in range(9 * (int(max(self.size)) // 2 + 1)):  # Out to the sheet's size, 2 mm at a time
            q = vertex + (radius + 1.5 + 2.0 * (step // 9)) * outward + onp.array([0, 1.5 * _LINE * [0, -1, 1, -2, 2, -3, 3,
                                                                                                    -4, 4][step % 9]])
            x0 = q[0] if outward[0] >= 0 else q[0] - width
            box = (x0 - 0.5, x0 + width + 0.5, q[1] - _LINE / 2, q[1] + _LINE / 2)
            inside = (box[0] < points[:, 0]) & (points[:, 0] < box[1]) & (box[2] < points[:, 1]) & (points[:, 1] < box[3])
            if not inside.any() and not any(
                b[0] < box[1] and box[0] < b[1] and b[2] < box[3] and box[2] < b[3] for b in taken or []
            ):
                break
        if taken is not None:
            taken.append(box)
        if lines is not None:
            lines.append(_sampled([vertex, vertex + (radius + 3) * onp.array([onp.cos(theta[0]), onp.sin(theta[0])])]))
            lines.append(vertex + radius * onp.stack([onp.cos(theta), onp.sin(theta)], axis=-1))
        self.text(q, label, ha="left" if outward[0] >= 0 else "right", va="center")

    def table(self, xy: _Point, rows: Sequence[str], title: str = "") -> float:
        """Lines of monospaced text below the sheet point `xy` [mm], after a bold `title`; returns their bottom [mm]."""
        x, y = xy
        if title:
            self.text((x, y), title, weight="bold")
            y -= _LINE
        for row in rows:
            self.text((x, y), row)
            y -= _LINE
        return y

    def scale_bar(self, xy: _Point, scale: float, length: float = 100.0) -> None:
        """A bar `length` [mm on paper] long, in five steps, labeled with the length it stands for at 1:`scale`."""
        x, y = xy
        for i in range(5):
            self.ax.add_artist(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
                (x + i * length / 5, y), length / 5, 1.5, fc=_INK if i % 2 == 0 else "white", ec=_INK, lw=self.lw("thin"),
                zorder=12))
        per_mm = 1e-3 if self.style.unit == "m" else 1.0  # Of the drawing's unit per mm of the airplane
        for i in (0, 5):
            self.text((x + i * length / 5, y + 2.5), f"{i * length / 5 * scale * per_mm:g}", ha="center", va="bottom")
        self.text((x + length + 3, y), f"{self.style.unit} AT {_scale_text(scale)}", va="bottom")

    def _draw_title_block(self) -> None:
        for artist in self._title_block_artists:
            artist.remove()
        before = set(self.ax.get_children())
        block = self.title_block
        if isinstance(block.design_id, _Pending) and self._design_id_later is not None:  # Not set since: the git hash
            block.design_id = self._design_id_later()
        self._design_id_later = None
        w, h = block.size
        x0, y0 = self.size[0] - self.margin - w, self.margin
        self.rectangle((x0, y0), (x0 + w, y0 + h), lw=self.lw("outline"))
        rows = block.rows()
        row_h = h / len(rows)
        for i, (left, right) in enumerate(rows):
            y = y0 + h - (i + 1) * row_h
            if i:
                self.line([[x0, y + row_h], [x0 + w, y + row_h]], lw=self.lw("thin"))
            size = 9.0 if i == 0 else _FONT_SIZE
            self.text((x0 + 2, y + 2), left, size=size, weight="bold" if i < 2 else "normal")
            self.text((x0 + w - 2, y + 2), right, size=_FONT_SIZE, ha="right")
        self._third_angle_symbol((x0 - 20, y0 + 6))
        self._title_block_artists = [a for a in self.ax.get_children() if a not in before]

    def _third_angle_symbol(self, xy: _Point) -> None:
        """The symbol of third-angle projection: a truncated cone's side view, its end view to the left."""
        x, y = xy
        self.line([[x + 6, y + 2], [x + 16, y], [x + 16, y + 10], [x + 6, y + 8], [x + 6, y + 2]], lw=self.lw("thin"))
        theta = onp.linspace(0, 2 * onp.pi, 61)
        for r in (5.0, 3.0):
            self.line(onp.stack([x + 0.5 + r * onp.cos(theta) - 3, y + 5 + r * onp.sin(theta)], axis=-1), lw=self.lw("thin"))
        self.text((x - 8, y - 4), "THIRD ANGLE", size=5.5)

    def save(self, path: str | Path, dpi: float | None = None) -> Path:
        """Save this sheet alone (sheet 1 of 1), as PDF or by the suffix of `path`."""
        self._draw_title_block()
        path = _to_write(path)
        with _rc():
            self.fig.savefig(path, dpi=dpi)
        return path

    def close(self) -> None:
        import matplotlib.pyplot as plt

        plt.close(self.fig)


def _exact(artist: Any) -> Any:
    """
    An artist whose paths Matplotlib never simplifies, so that each of their points is where the drawing puts it, in
    the PDF too; returns it. A path of 128 points or more is simplified by default (`path.simplify`, decided when the
    path is made, such as when a line is added), which drops points that lie within 1/9 pixel of a straight line.
    """
    paths = artist.get_paths() if hasattr(artist, "get_paths") else [artist.get_path()]
    for path in paths:
        path.should_simplify = False
    return artist


def _shade(color: str | None) -> tuple[float, float, float]:
    """A darker shade of a fill, for the hatch over it: its color at half its brightness (gray without a fill)."""
    from matplotlib.colors import to_rgb

    r, g, b = to_rgb(color) if color is not None else (0.7, 0.7, 0.7)
    return 0.5 * r, 0.5 * g, 0.5 * b


def _rc() -> Any:
    """
    Matplotlib's settings for saving sheets: fonts embedded as TrueType, as print shops and PDF/A prefer; paths made
    while saving not simplified (those made before are not, by `_exact()`); hatches in fine lines (`DrawingStyle.LINE_WIDTHS`).
    """
    import matplotlib

    return matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42, "path.simplify": False,
                                  "hatch.linewidth": _LINE_WIDTHS["fine"] * 72 / _MM_PER_INCH})


class _SheetSource(Protocol):
    """What a drawing package can add: anything that draws its sheets for the package's airplane."""

    def sheets(self, package: "DrawingPackage") -> list[Sheet]: ...


class DrawingPackage:
    """
    A drawing package: sheets in order, saved as one multi-page PDF, each with its title block (sheet n of N).

    `design_id` is every title block's DESIGN field; by default, the git hash of the folder the script runs in, shown
    only when that folder is in a git repository. `style` (a `DrawingStyle`) is every sheet's: its colors, patterns,
    line widths and units (with "auto", each sheet's by its own subject: the airplane's three-view, a rib
    sheet's largest part; see `DrawingStyle.for_size()`).

    >>> import aerosandbox.manufacturing as mfg
    >>> pkg = mfg.DrawingPackage(airplane, name="Feather", paper="tabloid")
    >>> pkg.add(mfg.ThreeView())
    >>> pkg.save("drawings/feather.pdf")

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    def __init__(
        self,
        airplane: "Airplane | None" = None,
        name: str | None = None,
        paper: _Paper = "letter",
        design_id: str | None = None,
        style: DrawingStyle | None = None,
    ):
        self.airplane = airplane
        self.name = name if name is not None else (getattr(airplane, "name", None) or "Airplane")
        self.paper = paper
        self.design_id = design_id if design_id is not None else _git_hash()
        self.style = style if style is not None else DrawingStyle()
        self._resolved: dict = {}  # The style of its sheets of a whole airplane, by `id()`
        self.sheets: list[Sheet] = []

    def _style_of(self, airplane: "Airplane | None") -> DrawingStyle:
        """`style.resolved(airplane)`, once for each airplane."""
        if id(airplane) not in self._resolved:
            self._resolved[id(airplane)] = (airplane, self.style.resolved(airplane))  # Kept, so its id stays its own
        return self._resolved[id(airplane)][1]

    def add(self, item: "Sheet | _SheetSource") -> list[Sheet]:
        """
        Add a sheet, or the sheets that `item` draws for this package's airplane; returns those added. Pyplot lets go of
        their figures, which the package keeps: a package of many sheets leaves no figures open.
        """
        import matplotlib.pyplot as plt

        new = [item] if isinstance(item, Sheet) else item.sheets(self)
        for sheet in new:
            plt.close(sheet.fig)  # It still draws and saves
        self.sheets.extend(new)
        return new

    def save(self, path: str | Path) -> Path:
        """Write the sheets to one PDF at `path`, numbering them; returns the path."""
        from matplotlib.backends.backend_pdf import PdfPages

        path = _to_write(path)
        with _rc(), PdfPages(path, metadata={"Title": self.name, "Creator": _software()}) as pdf:
            for i, sheet in enumerate(self.sheets):
                block = sheet.title_block
                block.name, block.design_id, block.sheet, block.of = self.name, self.design_id, i + 1, len(self.sheets)
                sheet._draw_title_block()
                pdf.savefig(sheet.fig)
        return path

    def close(self) -> None:
        for sheet in self.sheets:
            sheet.close()


##### Outlines from AeroSandbox's own geometry, in airplane axes [m]


_Skin = tuple[onp.ndarray, tuple[bool, bool]]  # A loft (point, xsec, xyz) [m], and whether each end is an outline


def _wing_skins(wing: "Wing") -> list[_Skin]:
    """
    The polygon loft of a wing at zero deflection, for each half. A symmetric wing's halves that meet on the plane of
    symmetry are open there: their root section is no outline.
    """
    points, _ = wing._skin_outlines()
    points = _numbers(points, f"the skin of the wing '{wing.name}'", 3)
    if not wing.symmetric:
        return [(points, (True, True))]
    size = float(onp.ptp(points.reshape(-1, 3), axis=0).max())
    ends = (bool(onp.abs(points[:, 0, 1]).max() > 1e-9 * size), bool(onp.abs(points[:, -1, 1]).max() > 1e-9 * size))
    y = points[..., 1]
    if ((y.min(axis=0) < -1e-9 * size) & (y.max(axis=0) > 1e-9 * size)).all():  # Every section across the plane of
        return [(points, (True, True))]  # symmetry (a fin given as symmetric): its mirror image lies on itself
    return [(points, ends), (points * onp.array([1.0, -1.0, 1.0]), ends)]


def _fuselage_skin(fuselage: "Fuselage", n: int = 72) -> onp.ndarray:
    """A fuselage's cross-sections, joined by straight lines: (point, xsec, xyz) [m]."""
    theta = onp.linspace(0, 2 * onp.pi, n + 1)[:-1]
    outlines = [_numbers(o, f"the fuselage '{fuselage.name}'", 2) for o in fuselage._get_outlines(theta)]
    return onp.stack(outlines, axis=1)


def _sampled(polyline: Any, step: float = 0.4) -> onp.ndarray:
    """Points along a polyline (n, 2) [mm], at most `step` apart."""
    polyline = onp.asarray(polyline, dtype=float)
    if len(polyline) < 2:
        return polyline
    a, d = polyline[:-1], onp.diff(polyline, axis=0)
    counts = (onp.linalg.norm(d, axis=1) / step).astype(int) + 2  # Of each segment, both ends included
    segment = onp.repeat(onp.arange(len(a)), counts)
    t = (onp.arange(counts.sum()) - onp.repeat(onp.cumsum(counts) - counts, counts)) / (counts - 1)[segment]
    return a[segment] + t[:, None] * d[segment]


_DUPLICATE = 0.3  # [mm] A hidden line this near a line drawn, or a longer hidden line, is left out: none doubles up


def _composite(colors: Sequence[str | None], opacity: float) -> Any:
    """
    The one color of an area where solids of `colors` (nearest first; None: white) lie over one another, each of
    `opacity`, on white paper: the nearest's at opacity 1, else composited from the farthest forward.
    """
    from matplotlib.colors import to_hex, to_rgb

    if opacity >= 1:
        return colors[0] or "white"
    rgb = onp.ones(3)
    for color in reversed(colors):
        rgb = opacity * onp.asarray(to_rgb(color or "white")) + (1 - opacity) * rgb
    return to_hex((float(rgb[0]), float(rgb[1]), float(rgb[2])))


def _region_patch(regions: Sequence[Any], color: Any, zorder: float, shift: Any = (0.0, 0.0)) -> Any:
    """One patch of disjoint (multi)polygons [mm] with their holes, moved by `shift` [mm], filled in `color`."""
    import shapely
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    verts, codes = [], []
    for region in regions:
        for g in getattr(region, "geoms", [region]):
            if g.is_empty:
                continue
            g = shapely.geometry.polygon.orient(g, 1.0)  # Holes wound against the outline: nonzero fills leave them
            for ring in [g.exterior, *g.interiors]:
                xy = onp.asarray(ring.coords) + onp.asarray(shift)
                verts += [xy, xy[:1]]
                codes += [[Path.MOVETO] + [Path.LINETO] * (len(xy) - 1) + [Path.CLOSEPOLY]]
    if not verts:
        return None
    path = Path(onp.concatenate(verts), onp.concatenate(codes).astype(Path.code_type))
    return _exact(PathPatch(path, facecolor=color, edgecolor=color, lw=0.3, zorder=zorder))


def _dashed(pieces: Sequence[onp.ndarray], drawn: Sequence[onp.ndarray], step: float = 0.1) -> list[onp.ndarray]:
    """
    Hidden pieces (polylines [mm]) as polylines joined where they meet, without what lies within `_DUPLICATE` of a
    line drawn or of a longer hidden line, tested at points `step` [mm] apart: so that a hidden line behind a seen one,
    as a far wing's behind the near one, does not double it.
    """
    import shapely

    if not len(pieces):
        return []
    merged = shapely.line_merge(shapely.union_all([shapely.LineString(p) for p in pieces], grid_size=1e-6))
    from aerosandbox.manufacturing.outputs._visibility import _polylines

    lines = sorted(_polylines(merged), key=lambda xy: -float(onp.linalg.norm(onp.diff(xy, axis=0), axis=1).sum()))
    if not lines:
        return []
    samples = [_sampled(xy, step) for xy in lines]
    which = onp.repeat(onp.arange(len(samples)), [len(s) for s in samples])
    points = shapely.points(onp.concatenate(samples))
    bad = onp.zeros(len(points), bool)
    if len(drawn):
        i, _ = shapely.STRtree([shapely.LineString(p) for p in drawn]).query(points, predicate="dwithin", distance=_DUPLICATE)
        bad[i] = True
    a, b = shapely.STRtree(points).query(points, predicate="dwithin", distance=_DUPLICATE)
    bad[a[which[b] < which[a]]] = True  # Near a longer hidden line
    out = []
    for k, s in enumerate(samples):
        keep = ~bad[which == k]
        edges = onp.flatnonzero(onp.diff(onp.r_[0, keep.astype(int), 0]))
        for i0, i1 in zip(edges[::2], edges[1::2]):
            run = s[i0:i1]
            if len(run) >= 2 and onp.linalg.norm(onp.diff(run, axis=0), axis=1).sum() > 0.5:
                out.append(run)
    return out


def _draw_scene(sheet: Sheet, scene: Any, zones: bool = True, zorder: float = 1.0) -> list[onp.ndarray]:
    """
    Draw what a scene (`_visibility.Scene`) shows, none of it over another, so that the order does not matter: each
    area in its one color (`_composite()`), the seen outlines heavy, the outlines of the solids' `zones` (with `zones`)
    thin where seen, and with the style's `hidden_lines`, what other solids hide, thin and dashed. Returns the seen
    outlines' points [mm].
    """
    from matplotlib.collections import LineCollection

    style = sheet.style
    _fill_scene(sheet, _scene_fills(scene, style, zones), zorder)
    seen = list(scene.seen)
    thin, thin_hidden = [], []
    for b, solid in enumerate(scene.solids if zones else []):
        for polygon, _ in solid.zones:
            s, h = scene.on(b, onp.concatenate([polygon, polygon[:1]]))
            thin += s
            thin_hidden += h
    if style.hidden_lines:
        hidden = _dashed(list(scene.hidden) + thin_hidden, seen + thin)
        if hidden:
            sheet.ax.add_artist(_exact(LineCollection(hidden, colors=_INK, linewidths=sheet.lw("thin"),
                                                      linestyles=[_HIDDEN], zorder=zorder + 0.8, capstyle="butt")))
    if thin:
        sheet.ax.add_artist(_exact(LineCollection(thin, colors=_INK, linewidths=sheet.lw("thin"), zorder=zorder + 0.9)))
    if seen:
        sheet.ax.add_artist(_exact(LineCollection(seen, colors=_INK, linewidths=sheet.lw("heavy"), zorder=zorder + 1,
                                                  capstyle="round", joinstyle="round")))
    return [_sampled(s) for s in seen]


def _scene_fills(scene: Any, style: DrawingStyle, zones: bool = True) -> list[tuple[Any, list]]:
    """A scene's areas by their one color (`_composite()`): [(color, [(multi)polygon [mm], ...])]."""
    by_color: dict = {}
    for region, colors in scene.layers(zones):
        by_color.setdefault(_composite(colors, style.fill_opacity), []).append(region)
    return list(by_color.items())


def _fill_scene(sheet: Sheet, fills: list[tuple[Any, list]], zorder: float, shift: Any = (0.0, 0.0)) -> None:
    """Fill a scene's areas (`_scene_fills()`), moved by `shift` [mm]."""
    for color, regions in fills:
        patch = _region_patch(regions, color, zorder, shift)
        if patch is not None:
            sheet.ax.add_artist(patch)


def _segments(ring: onp.ndarray) -> onp.ndarray:
    """The segments (n - 1, 2, d) of a polyline (n, d)."""
    return onp.stack([ring[:-1], ring[1:]], axis=1)


def _draw_pieces(sheet: Sheet, pieces: Any, lw: float, zorder: float, color: str = _INK,
                 dashed: bool = False, shift: Any = (0.0, 0.0), window: tuple[float, ...] | None = None) -> None:
    """Draw polylines (n, 2) [mm] (dashed: as hidden lines), moved by `shift` [mm], those that meet `window` (x0, x1,
    y0, y1) [mm]."""
    from matplotlib.collections import LineCollection

    pieces = [onp.asarray(p, dtype=float) + onp.asarray(shift) for p in pieces]
    if window is not None:
        pieces = [p for p in pieces if _meets(p, window)]
    if pieces:
        sheet.ax.add_artist(_exact(LineCollection(pieces, colors=color, linewidths=lw, zorder=zorder,
                                                  linestyles=[_HIDDEN] if dashed else ["-"],
                                                  capstyle="butt" if dashed else "round")))


def _part_scene(volumes: Sequence["Volume"], view: View, style: DrawingStyle) -> Any:
    """The scene (`_visibility.Scene`) of placed parts in a view, each a solid of its mesh in its kind's color."""
    from aerosandbox.manufacturing.outputs._visibility import Scene, Solid

    solids = [Solid.of_mesh(*v.mesh(), fill=style.color(v.group, v.name), name=v.name) for v in volumes]
    return Scene(view, solids, see_through=style.fill_opacity < 1) if solids else None


def _control_surface_areas(wing: "Wing", style: DrawingStyle) -> list[tuple[onp.ndarray, str | None]]:
    """
    The area of each trailing-edge control surface of a wing, from its hinge line to the trailing edge, on each panel
    it spans (of the wing as given, not its mirror image; in the plane of the chord lines, to draw from above), with its
    fill (of the kind "control_surface", or by its name).
    """
    te = onp.asarray(wing._compute_points(1.0), dtype=float)
    out = []
    for i, xsec in enumerate(wing.xsecs[:-1]):
        for surface in xsec.control_surfaces:
            if not surface.trailing_edge:
                continue
            hinge = onp.asarray(wing._compute_points(float(surface.hinge_point)), dtype=float)[i : i + 2]
            polygon = onp.concatenate([hinge, te[i : i + 2][::-1]])
            color = style.color("control_surface", surface.name)
            out.append((polygon, color))
    return out


def _summary(values: Sequence[float], of: str) -> str:
    """
    A list of values (degrees) for the three-view's data table of `of` (plural, such as "sections"): one as itself ("3.43
    (one panel)"); two or more, all equal, as one ("0.00 at both sections", "0.00 at all 16 sections"); else up to 4
    listed, root first; else the root's, the tip's and the range. The values at each section stay in `dimensions`.
    """
    texts = [f"{v:.2f}" for v in values]
    if len(values) == 1:
        return f"{texts[0]} (one {of.removesuffix('s')})"
    if len(set(texts)) == 1:
        return f"{texts[0]} at {'both' if len(values) == 2 else f'all {len(values)}'} {of}"
    if len(values) <= 4:
        return ", ".join(texts) + f" ({of} in order)"
    return f"{texts[0]} root, {texts[-1]} tip, range {min(values):.2f} to {max(values):.2f} ({len(values)} {of})"


def _is_fin(wing: "Wing") -> bool:
    """
    Whether a wing is a fin: not symmetric, and spanning more in z than in y. Its span (height) and chords are
    dimensioned in the side view, and its cant is not. Every other wing (a V-tail too) is dimensioned in the top
    view, its dihedral in the front view.
    """
    le = wing._compute_points(0.0)
    return not wing.symmetric and bool(abs(le[-1, 2] - le[0, 2]) > abs(le[-1, 1] - le[0, 1]))


def _drawn(dihedral_deg: float) -> bool:
    """Whether a panel's dihedral is drawn as an angle in the front view (else it is only in the data table)."""
    return abs(dihedral_deg) >= 0.05


def _straight(points: onp.ndarray, tolerance: float) -> bool:
    """Whether points (n, 2) [mm] lie within `tolerance` [mm] of the straight line through the first and the last."""
    along = points[-1] - points[0]
    normal = onp.array([-along[1], along[0]]) / max(float(onp.linalg.norm(along)), 1e-12)
    return bool(onp.max(onp.abs((points - points[0]) @ normal)) <= tolerance)


def _mac(wing: "Wing") -> tuple[float, onp.ndarray]:
    """The mean aerodynamic chord of a wing [m] and the point of its leading edge on the right half [m]."""
    areas = onp.asarray(wing.area(per_section=True), dtype=float)
    leading_edges = onp.asarray(wing.aerodynamic_center(chord_fraction=0, per_section=True), dtype=float)
    return float(wing.mean_aerodynamic_chord()), areas @ leading_edges / onp.sum(areas)


class ThreeView:
    """
    The dimensioned three-view of an airplane in third-angle projection: the front view, the top view above it and the
    right-side view to its right (see this module's notes), at one drafting scale, with a data table, a scale bar and
    the title block.

    The outlines are AeroSandbox's own geometry: the wings' polygon lofts (the airfoils' points, joined straight along
    the span, at zero control deflection) and the fuselages' cross-sections, joined straight. A propeller (`asb.Propeller`) is
    drawn by its blades and its hub (`Propeller.mesh_body()`), other propulsors not at all. Each view keeps its
    dimensions as data (`View.dimensions`; all of them in `dimensions`), in the units written on the sheet.

    Dimensioned: the span of each wing, its root and tip chords (true lengths, along the chord lines), its mean
    aerodynamic chord and where it is, the dihedral of each of its panels (but a fin's) and the incidence of each
    cross-section; the airplane's length and height; and with `mass_props`, the center of gravity, and with `op_point`
    too, the static margin (from `AeroBuildup`, about the center of gravity, in % of the first wing's MAC). The front
    view has one angle for the panels that it draws as one straight line, with the range of their dihedrals where they
    differ; `dimensions` has each panel's.

    The wings and fuselages are filled in their kinds' colors ("wing", "fuselage", or by their names; see
    `DrawingStyle`), the trailing-edge control surfaces' areas in the top view in theirs ("control_surface").

    `design_id` is the title block's DESIGN field; by default, the git hash of the folder the script runs in, shown
    only when that folder is in a git repository (a `DrawingPackage` sets its own). `style` (a `DrawingStyle`) is for
    a three-view drawn alone (`draw()`); in a package, the package's style.

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    def __init__(
        self,
        airplane: "Airplane | None" = None,
        mass_props: "MassProperties | None" = None,
        op_point: "OperatingPoint | None" = None,
        paper: _Paper | None = None,
        scale: float | None = None,
        design_id: str | None = None,
        style: DrawingStyle | None = None,
    ):
        self.airplane = airplane
        self.design_id = design_id
        self.style = style
        self.mass_props = mass_props
        self.op_point = op_point
        self.paper = paper
        self.scale = scale
        self.views: dict[str, View] = {}
        self._table: list[Dimension] = []

    @property
    def dimensions(self) -> list[Dimension]:
        """Every dimension of the drawn sheet, of all views and the data table."""
        return [d for view in self.views.values() for d in view.dimensions] + self._table

    def sheets(self, package: DrawingPackage) -> list[Sheet]:
        airplane = package.airplane if self.airplane is None else self.airplane
        return [self._draw(airplane, self.paper or package.paper, package._style_of(airplane), package.design_id)]

    def draw(self, airplane: "Airplane | None" = None, paper: _Paper | None = None) -> Sheet:
        """Draw the three-view on a new sheet (landscape `paper`, default "letter") and return it."""
        airplane = self.airplane if airplane is None else airplane
        return self._draw(airplane, paper, (self.style or DrawingStyle()).resolved(airplane))

    def _draw(self, airplane: "Airplane | None", paper: _Paper | None, style: DrawingStyle,
              design_id: str | None = None) -> Sheet:
        airplane = self.airplane if airplane is None else airplane
        if airplane is None:
            raise ValueError("Give `ThreeView` the airplane to draw.")
        design_id = self.design_id if design_id is None else design_id
        sheet = Sheet(paper or self.paper or "letter", title="THREE-VIEW", design_id=design_id, style=style)
        sheet.title_block.name = airplane.name or "Airplane"
        self._style = style
        wings = self._wings = list(airplane.wings)
        lofts = [_wing_skins(wing) for wing in wings] + [[(_fuselage_skin(f), (True, True))] for f in airplane.fuselages]
        from aerosandbox.geometry.airplane import _has_blades

        blades = []  # A propeller's blades, drawn only: the first one's skin, turned; and its hub (`Propeller._hub()`)
        for p in airplane.propulsors:
            if _has_blades(p):
                blade = p._blade(points_per_side=7)  # Enough for a propeller on a sheet: its chords are a few mm there
                skin = _wing_skins(blade)
                blades += [(p, [(p._turned(points, angle), ends) for points, ends in skin]) for angle in p._turns()]
                hub = p._hub(skin[0][0][:, 0])
                if hub is not None:
                    theta = onp.linspace(0, 2 * onp.pi, 37)[:-1]
                    rings = [onp.stack(hub.get_disk_3D_coordinates(theta, end), axis=1) for end in (0, 1)]
                    blades.append((p, [(onp.stack(rings, axis=1), (True, True))]))
        skins = [skin for body in lofts for skin in body] + [skin for _, body in blades for skin in body]
        if not skins:
            sheet.close()
            raise ValueError("The airplane has no wings or fuselages to draw.")
        self._skins = skins
        everything = onp.concatenate([s.reshape(-1, 3) for s, _ in skins])
        lo, hi = everything.min(axis=0), everything.max(axis=0)
        extent = hi - lo
        flat = [w for w in wings if not _is_fin(w)]
        tall = [w for w in wings if _is_fin(w)]

        ### The scale, and where the views go
        left, bottom, right, top = sheet.content
        gap = 22.0  # Between the front and side views, for dimensions [mm]
        below_top = 13.0 + _LINE  # The front wing's MAC station, below the top view
        gap_top = below_top + 14.0  # Between the top and front views, also for the top view's name
        room_left = _CHAR * len("0000.0 tip") + 10.0  # For the tip chords, left of the top view
        room_right = _CHAR * len("0000.0 root") + 10.0  # For the root chords, right of it
        room_top = 10.0 + 7.0 * len(flat)  # For the spans, above the top view
        room_bottom = 9.0 + 2 * _LINE + 6.0  # For the length and the side view's name, below it
        table = self._table_rows(airplane, wings)
        table = [table[0], *_wrapped(table[1:], _TABLE_WIDTH)]  # A list per cross-section wraps: it never sets the scale
        table_width = max(len(r) for r in table) * _CHAR + 4
        table_height = (len(table) + 1) * _LINE

        def fits(n: float) -> bool:
            k = 1000 / n
            width = room_left + extent[1] * k + room_right + gap + max(extent[0] * k + 18, table_width)
            height = room_bottom + extent[2] * k + gap_top + extent[0] * k + room_top
            side_top = bottom + room_bottom + extent[2] * k + 8 + 14 * len(tall) + _LINE
            return width <= right - left and height <= top - bottom and top - side_top >= table_height + 4

        if self.scale is not None:
            n = self.scale
        else:
            beyond = (m * 10.0**e for e in range(4, 12) for m in (2, 5, 10))  # On past SCALES, so that any airplane fits
            found = next((n for n in (*SCALES, *beyond) if fits(n)), None)
            if found is None:  # Only if its data table does not fit
                sheet.close()
                raise ValueError(
                    f"The three-view of '{airplane.name}' does not fit on {sheet.paper} at any drafting scale: its data "
                    f"table takes more room than the sheet has. Give a larger `paper`."
                )
            n = found
        k = 1000 / n
        sheet.scale = sheet.title_block.scale = _scale_text(n)
        x_front = left + room_left + hi[1] * k  # Sheet x of y = 0 in the front and top views
        y_front = bottom + room_bottom - lo[2] * k  # Sheet y of z = 0 in the front and side views
        y_top = y_front + hi[2] * k + gap_top - lo[0] * k  # Sheet y of x = 0 in the top view
        x_side = x_front - lo[1] * k + room_right + gap - lo[0] * k  # Sheet x of x = 0 in the side view
        front = View("front", (0, -1, 0), (0, 0, 1), n, (x_front, y_front))
        top_view = View("top", (0, -1, 0), (1, 0, 0), n, (x_front, y_top))
        side = View("side", (1, 0, 0), (0, 0, 1), n, (x_side, y_front))
        self.views = {"front": front, "top": top_view, "side": side}
        from aerosandbox.manufacturing.outputs._visibility import Scene, Solid

        solids = []  # Each wing (both halves) and each fuselage a solid, its control surfaces' areas on it
        for body, wing in zip(lofts, wings):
            own = _control_surface_areas(wing, style)
            mirrored = [(p * onp.array([1.0, -1.0, 1.0]), c) for p, c in own] if wing.symmetric else []
            solids.append(Solid.of_lofts(body, k, style.color("wing", wing.name), own + mirrored, wing.name or ""))
        for body, fuselage in zip(lofts[len(wings):], airplane.fuselages):
            solids.append(Solid.of_lofts(body, k, style.color("fuselage", fuselage.name), (), fuselage.name or ""))
        for propeller, body in blades:
            solids.append(Solid.of_lofts(body, k, style.color("propeller", propeller.name), (), propeller.name or ""))
        self._scenes = {name: Scene(view, solids, see_through=style.fill_opacity < 1) for name, view in self.views.items()}
        self._outlines = {name: _draw_scene(sheet, scene, zones=name == "top") for name, scene in self._scenes.items()}
        self._captions: list[tuple[float, float, float, float]] = []

        ### The views' names
        for view, name in [(front, "FRONT VIEW"), (top_view, "TOP VIEW"), (side, "RIGHT SIDE VIEW (AIRPLANE'S LEFT)")]:
            corners = view(onp.array([lo, hi, [lo[0], hi[1], lo[2]], [hi[0], lo[1], hi[2]]]))
            x_mid = (corners[:, 0].min() + corners[:, 0].max()) / 2
            below = {"top": below_top, "front": 0.0, "side": 9.0 + _LINE}[view.name]  # Dimensions under it
            y = corners[:, 1].min() - below - 5.0
            sheet.text((x_mid, y), name, weight="bold", ha="center", va="top")
            width = len(name) * _CHAR
            self._captions.append((x_mid - width / 2 - 1, x_mid + width / 2 + 1, y - _LINE - 1, y + 1))

        self._dimension(sheet, airplane, flat, tall, lo, hi)
        self._draw_cg(sheet, airplane, wings)

        ### The data table, right of the top view; notes and the scale bar in the title block's band
        x_table = top_view([0, lo[1], 0])[0] + room_right + gap
        sheet.table((x_table, top - _LINE), table[1:], title=table[0])
        notes = [
            f"DIMENSIONS IN {style.unit}, ANGLES IN DEGREES. THIRD-ANGLE PROJECTION.",
            "CHORDS ARE TRUE LENGTHS. OUTLINES AT ZERO CONTROL DEFLECTION.",
            "AIRPLANE AXES: x AFT, y RIGHT, z UP, FROM THE AIRPLANE'S ORIGIN.",
        ]
        sheet.table((sheet.margin + 4, sheet.margin + 4 + 2 * _LINE), notes)
        sheet.scale_bar((sheet.margin + 4, sheet.margin + 6 + 3 * _LINE), n, 100.0 if sheet.size[0] > 300 else 50.0)
        sheet.dimensions = self.dimensions
        sheet._draw_title_block()  # Drawn again, with the package's fields, when a package saves it
        return sheet

    ##### The parts of the drawing

    def _table_rows(self, airplane: "Airplane", wings: list["Wing"]) -> list[str]:
        """The data table's rows (the first is its title); adds the dimensions that only it shows."""
        u = self._style
        rows = [f"DATA ({u.unit}, deg)"]
        self._table = []
        everything = onp.concatenate([s.reshape(-1, 3) for s, _ in self._skins])
        extent = everything.max(axis=0) - everything.min(axis=0)
        self._table.append(Dimension("overall width", u.value(float(extent[1])), u.unit,
                                     "y extent of all outlines", "table"))
        rows.append(f"Overall length {u.text(extent[0])}, width {u.text(extent[1])}, "
                    f"height {u.text(extent[2])}")

        def add(name: str, value: float, unit: str, measures: str, text: str) -> None:
            self._table.append(Dimension(name, value, unit, measures, "table"))
            rows.append(text)

        for wing in wings:
            name = wing.name or "Wing"
            mac, le = _mac(wing)
            twists = [float(_numbers(x.twist_deg, f"the twist of '{name}'", 0)) for x in wing.xsecs]
            rows.append(f"{name}:")
            add(f"{name}: MAC", u.value(mac), u.unit, f"Wing '{name}'.mean_aerodynamic_chord()",
                f"  MAC {u.text(mac)}")
            for axis, value in zip("xyz", le):
                self._table.append(Dimension(f"{name}: MAC leading edge {axis}", u.value(float(value)), u.unit,
                                             f"Wing '{name}': leading edge of the MAC on the right half", "table"))
            rows.append(f"  MAC LE at x {u.text(le[0])}, y {u.text(le[1])}, z {u.text(le[2])}")
            for i, twist in enumerate(twists):
                self._table.append(Dimension(f"{name}: incidence {i}", round(twist, 2), "deg",
                                             f"Wing '{name}'.xsecs[{i}].twist_deg", "table"))
            rows.append("  incidence " + _summary(twists, "sections"))
            le_points = wing._compute_points(0.0)
            dihedrals = [
                float(onp.degrees(onp.arctan2(q[2] - p[2], abs(q[1] - p[1]))))
                for p, q in zip(le_points[:-1], le_points[1:])
            ]
            if _is_fin(wing):
                rows.append("  (a fin: dihedral not dimensioned)")
            else:
                for i, d in enumerate(dihedrals):
                    if _drawn(d):  # In the front view
                        continue
                    self._table.append(Dimension(f"{name}: dihedral {i}", round(d, 2), "deg",
                                                 f"Wing '{name}': xsecs {i} to {i + 1}, leading edges in front view",
                                                 "table"))
                rows.append("  dihedral " + _summary(dihedrals, "panels"))
        if self.mass_props is not None:
            cg = _numbers(onp.array(self.mass_props.xyz_cg, dtype=float), "the center of gravity", 1)
            for axis, value in zip("xyz", cg):
                self._table.append(Dimension(f"CG {axis}", u.value(value), u.unit,
                                             f"MassProperties.{axis}_cg", "table"))
            rows.append(f"CG at x {u.text(cg[0])}, y {u.text(cg[1])}, z {u.text(cg[2])}")
            margins = self._static_margins(airplane, wings, cg)
            if margins is None:
                rows.append("static margin: give `op_point`")
            else:
                from aerosandbox.design_review import _decide_differently

                local, secant = margins
                shown = f" (over ±2°: {secant * 100:.2f}%)" if _decide_differently(local, secant) else ""
                add("static margin", round(local * 100, 2), "% MAC",
                    f"(x_np - x_cg) / MAC of '{wings[0].name}', AeroBuildup about the CG",
                    f"static margin {local * 100:.2f}% MAC of {wings[0].name or 'Wing'}{shown}")
                self._table.append(Dimension("static margin over ±2°", round(secant * 100, 2), "% MAC",
                                             "-(Cm(alpha + 2) - Cm(alpha - 2)) / (CL(alpha + 2) - CL(alpha - 2)) in "
                                             f"MAC of '{wings[0].name}', AeroBuildup about the CG", "table"))
        return rows

    def _static_margins(self, airplane: "Airplane", wings: list["Wing"], cg: onp.ndarray) -> tuple[float, float] | None:
        """The static margin, local and over +-2 degrees of angle of attack, as fractions of the first wing's MAC."""
        if self.op_point is None or not wings:
            return None
        from aerosandbox.aerodynamics.aero_3D.aero_buildup import AeroBuildup

        aero = AeroBuildup(airplane=airplane, op_point=self.op_point, xyz_ref=list(cg)).run_with_stability_derivatives(
            alpha=True, beta=False, p=False, q=False, r=False
        )
        both = self.op_point.copy()  # 2 degrees below and above, in one run
        both.alpha_deg = self.op_point.alpha_deg + onp.array([-2.0, 2.0])
        sides = AeroBuildup(airplane=airplane, op_point=both, xyz_ref=list(cg)).run()
        lift, moment = (onp.asarray(sides[key], dtype=float) for key in ("CL", "Cm"))
        mac = float(wings[0].mean_aerodynamic_chord())
        secant = -(moment[1] - moment[0]) / (lift[1] - lift[0]) * float(airplane.c_ref) / mac
        return (float(onp.asarray(aero["x_np"])) - float(cg[0])) / mac, secant

    def _dimension(
        self, sheet: Sheet, airplane: "Airplane", flat: list["Wing"], tall: list["Wing"], lo: onp.ndarray,
        hi: onp.ndarray,
    ) -> None:
        front, top, side = self.views["front"], self.views["top"], self.views["side"]
        top.dimensions, front.dimensions, side.dimensions = [], [], []
        u = sheet.style
        top_edge = top([hi[0], 0, 0])[1]

        ### Top view: spans above, chords left of each tip, MAC stations below
        for i, wing in enumerate(sorted(flat, key=lambda w: float(onp.ptp(w._compute_points(0.0)[:, 1])))):
            name = wing.name or "Wing"
            le, te = wing._compute_points(0.0), wing._compute_points(1.0)
            tip = int(onp.argmax(onp.abs(le[:, 1])))
            y_tip = abs(float(le[tip, 1]))
            y_other = -y_tip if wing.symmetric else float(le[int(onp.argmin(onp.abs(le[:, 1]))), 1])
            span = y_tip - y_other if wing.symmetric else abs(float(le[tip, 1]) - y_other)
            ends = [top([le[tip, 0], le[tip, 1], 0]), top([le[tip, 0], y_other, 0])]
            at = top_edge + 8.0 + 7.0 * i
            sheet.dimension(ends[0], ends[1], at, f"{u.text(span)}", "x")
            top.dimensions.append(Dimension(f"{name}: span", u.value(span), u.unit,
                                            f"Wing '{name}': y extent of the leading edges", "top"))
            # The tip chord beyond the tip on the +y side (the sheet's left), the root chord beyond the other side's
            side_sign = 1.0 if le[tip, 1] >= 0 else -1.0
            y_far = -y_tip if wing.symmetric else y_other
            for j, which, y_line in [(tip, "tip", side_sign * y_tip), (int(onp.argmin(onp.abs(le[:, 1]))), "root",
                                                                       side_sign * y_far)]:
                chord = float(_numbers(wing.xsecs[j].chord, f"a chord of '{name}'", 0))
                a, b = top(le[j] * onp.array([1, side_sign, 1])), top(te[j] * onp.array([1, side_sign, 1]))
                x_line = top([0, y_line, 0])[0] + (6.0 if which == "root" else -6.0) * side_sign
                sheet.dimension(a, b, x_line, f"{u.text(chord)} {which}", "y")
                top.dimensions.append(Dimension(f"{name}: {which} chord", u.value(chord), u.unit,
                                                f"Wing '{name}'.xsecs[{j}].chord", "top"))
            # The MAC: drawn at its station, its station dimensioned from the plane of symmetry
            mac, mac_le = _mac(wing)
            mac_le = mac_le * onp.array([1, side_sign, 1])
            ends_mac = top(onp.array([mac_le, mac_le + mac * onp.array([1.0, 0, 0])]))
            b = next(j for j, w in enumerate(self._wings) if w is wing)  # Seen where its wing is
            for piece in self._scenes["top"].on(b, onp.array([mac_le, mac_le + mac * onp.array([1.0, 0, 0])]))[0]:
                sheet.line(piece, color=_INK, lw=sheet.lw("thin"), zorder=16, ls=_CENTER)
            sheet.text(ends_mac[1] + onp.array([0, 1.5]), f"MAC {u.text(mac)}", ha="center", va="bottom", size=6)
            # Just ahead of the wing, but for the front wing, below the whole view (ahead of the nose)
            front_wing = all(le[:, 0].min() <= w._compute_points(0.0)[:, 0].min() for w in flat)
            base = top([lo[0], 0, 0])[1] - 7.0 if front_wing else top([le[:, 0].min(), 0, 0])[1] - 6.0
            y_root = 0.0 if wing.symmetric else float(le[int(onp.argmin(onp.abs(le[:, 1]))), 1])
            sheet.dimension(top([mac_le[0], y_root, 0]), top([mac_le[0], mac_le[1], 0]), base,
                            f"{name} MAC at y = {u.text(abs(mac_le[1] - y_root))}", "x")
            top.dimensions.append(Dimension(f"{name}: MAC station", u.value(abs(mac_le[1] - y_root)), u.unit,
                                            f"Wing '{name}': y of the MAC from its root", "top"))

        ### Front view: dihedral at the inboard leading edge of each run of panels that the sheet draws as one straight line
        ### (each vertex within half the outline's width of the line through its ends), on the right wing (the sheet's
        ### left); one label for each value of a wing, and none below the view's name
        taken = list(self._captions) + [(-1e9, 1e9, -1e9, self._captions[0][3])]
        lines = list(self._outlines["front"])
        half_width = sheet.lw("heavy") / 72 * _MM_PER_INCH / 2  # [mm]
        for wing in flat:
            name = wing.name or "Wing"
            le = wing._compute_points(0.0)
            if wing.symmetric:
                le = le * onp.array([1, onp.sign(le[-1, 1] - le[0, 1]) or 1.0, 1])
            drawn = onp.array([front(p) for p in le])
            dihedrals = [float(onp.degrees(onp.arctan2(q[2] - p[2], abs(q[1] - p[1])))) for p, q in zip(le[:-1], le[1:])]
            labeled = set()
            i = 0
            while i < len(dihedrals):
                if not _drawn(dihedrals[i]):
                    i += 1
                    continue
                j = i + 1  # The run is of the panels i to j - 1
                while j < len(dihedrals) and _drawn(dihedrals[j]) and _straight(drawn[i : j + 2], half_width):
                    j += 1
                vertex = drawn[i]
                direction = drawn[j] - vertex
                to = float(onp.degrees(onp.arctan2(direction[1], direction[0])))
                start = 180.0 if direction[0] < 0 else 0.0
                radius = min(18.0, 0.6 * float(onp.linalg.norm(direction)))
                low, high = (f"{d:.2f}" for d in (min(dihedrals[i:j]), max(dihedrals[i:j])))
                label = low if low == high else f"{low} to {high}"
                if label not in labeled:  # Each panel's value is in the data table and `dimensions`
                    sheet.angle(vertex, radius, start, to, f"{label}°", taken, lines)
                    labeled.add(label)
                for k in range(i, j):
                    front.dimensions.append(Dimension(f"{name}: dihedral {k}", round(dihedrals[k], 2), "deg",
                                                      f"Wing '{name}': xsecs {k} to {k + 1}, leading edges", "front"))
                i = j

        ### Side view: length below, height right, the fins' chords above
        a, b = side([lo[0], 0, lo[2]]), side([hi[0], 0, lo[2]])
        sheet.dimension(a, b, side([0, 0, lo[2]])[1] - 9.0, f"{u.text((hi[0] - lo[0]))}", "x")
        side.dimensions.append(Dimension("length", u.value(hi[0] - lo[0]), u.unit, "x extent of all outlines", "side"))
        a, b = side([hi[0], 0, lo[2]]), side([hi[0], 0, hi[2]])
        sheet.dimension(a, b, b[0] + 9.0, f"{u.text((hi[2] - lo[2]))}", "y")
        side.dimensions.append(Dimension("height", u.value(hi[2] - lo[2]), u.unit, "z extent of all outlines", "side"))
        for i, wing in enumerate(tall):
            name = wing.name or "Wing"
            le, te = wing._compute_points(0.0), wing._compute_points(1.0)
            z_top = side(hi)[1]
            root, tip = int(onp.argmin(le[:, 2])), int(onp.argmax(le[:, 2]))
            height = float(le[tip, 2] - le[root, 2])
            x_line = side([le[:, 0].min(), 0, 0])[0] - 6.0
            sheet.dimension(side(le[root]), side(le[tip]), x_line, f"{u.text(height)} span", "y")
            side.dimensions.append(Dimension(f"{name}: span", u.value(height), u.unit,
                                             f"Wing '{name}': z extent of the leading edges", "side"))
            for j, which, extra in [(int(onp.argmax(le[:, 2])), "tip", 0.0), (int(onp.argmin(le[:, 2])), "root", 7.0)]:
                chord = float(_numbers(wing.xsecs[j].chord, f"a chord of '{name}'", 0))
                sheet.dimension(side(le[j]), side(te[j]), z_top + 6.0 + extra + 14.0 * i,
                                f"{u.text(chord)} {which}", "x")
                side.dimensions.append(Dimension(f"{name}: {which} chord", u.value(chord), u.unit,
                                                 f"Wing '{name}'.xsecs[{j}].chord", "side"))

    def _draw_cg(self, sheet: Sheet, airplane: "Airplane", wings: list["Wing"]) -> None:
        """The center of gravity's symbol in the top and side views, if a mass model is given."""
        import matplotlib.patches as mpatches

        if self.mass_props is None:
            return
        cg = onp.array(self.mass_props.xyz_cg, dtype=float)
        for view in (self.views["top"], self.views["side"]):
            xy = view(cg)
            for i in range(4):
                sheet.ax.add_artist(mpatches.Wedge(tuple(xy), 2.0, 90 * i, 90 * (i + 1), fc=_INK if i % 2 else "white",
                                                  ec=_INK, lw=sheet.lw("thin"), zorder=18))
            sheet.text(xy + onp.array([2.8, -2.0]), "CG", size=6, va="top", zorder=18)


##### Sheets of a wing's structure, its parts and its jigs


_TABLE_FONT = 6.0  # [pt] Of tables
_TABLE_WIDTH = 66  # Characters of a line of the three-view's data table, which wraps longer ones
_REGISTRATION = 5.0  # [mm] Half the size of a registration mark's cross
_OVERLAP = 12.0  # [mm] Shared by two neighboring tiles of a drawing at 1:1, with the registration marks in it
_CHECK_SQUARE = 20.0  # [mm] The square of the check of a print's scale, in the band left of the title block
_CHECK_BAR = 100.0  # [mm] Its bar


def _plan_view(scale: float, origin: Any = (0.0, 0.0)) -> View:
    """The plan of a wing, seen from above: its span (y) to the sheet's right, its leading edge (-x) up."""
    return View("plan", (0, 1, 0), (-1, 0, 0), scale, origin)


def _fit(extent: Sequence[float], room: Sequence[float]) -> float:
    """The largest drafting scale 1:n (the least n of `SCALES`) at which an `extent` [mm at 1:1] fits in `room` [mm]."""
    return next((n for n in SCALES if all(e / n <= r for e, r in zip(extent, room))), SCALES[-1])


def _wing_of(airplane: "Airplane | None", wing: "str | Wing") -> "Wing":
    """The wing of this name in the airplane's tree, as given (in its own axes), or the wing itself."""
    if not isinstance(wing, str):
        return wing
    if airplane is None:
        raise ValueError(f"Give the airplane (as the package's) to find the wing {wing!r} in.")
    from aerosandbox.manufacturing.jigs import _find

    return _find(airplane.parts, wing)[0]


def _structure_of(wing: "Wing") -> Any:
    """The wing's structure (`mfg.WingStructure`), or None."""
    from aerosandbox.manufacturing.wing_structure import WingStructure

    found = [part for part in wing.parts if isinstance(part, WingStructure)]
    return found[0] if found else None


def _volumes_of(wing: "Wing") -> list["Volume"]:
    """The parts of the wing's structure, placed in the wing's axes (no mirror images)."""
    from aerosandbox.geometry.parts import Volume, _placed_parts

    structure = _structure_of(wing)
    return [] if structure is None else _placed_parts(structure._parts_in(wing), Volume)


def _in_axes(volume: "Volume", local: Any) -> onp.ndarray:
    """Points (n, 3) of a placed volume's own axes, in those it is placed in."""
    local = onp.asarray(local, dtype=float)
    return local if volume._xyz is None else onp.asarray(volume._xyz) + local @ onp.asarray(volume._axes).T


def _faces(volume: "Volume") -> list[onp.ndarray]:
    """A flat part's outline at each of its faces (two of (n, 3)) in the axes it is placed in; [] for other shapes."""
    from aerosandbox.geometry.part_shapes import Extrusion

    shape = volume._get_shape()
    if not isinstance(shape, Extrusion):
        return []
    ring = onp.concatenate([shape.outline, shape.outline[:1]])
    return [_in_axes(volume, onp.column_stack([ring, onp.full(len(ring), z)])) for z in (-shape.thickness / 2, shape.thickness / 2)]


def _key(sheet: Sheet, room: "_Room", xy: _Point, title: str, kinds: dict[str, tuple[str | None, str | None]]) -> float:
    """
    A key of the fills and hatches of kinds of parts at `xy` [mm], below its `title`: a swatch and a name for each of
    `kinds` ({kind: (fill, hatch)}), taking its room; returns its bottom [mm].
    """
    x, y = xy
    if not kinds:
        return y
    merged: dict[tuple[str | None, str | None], list[str]] = {}  # Kinds of one look on one line
    for kind, look in kinds.items():
        merged.setdefault(look, []).append(kind)
    kinds = {", ".join(names): look for look, names in merged.items()}
    room.table((x, y), [], title=title)
    line = _LINE * _TABLE_FONT / _FONT_SIZE
    step = 1.3 * line  # Swatches apart
    for g, (kind, (color, hatch)) in enumerate(kinds.items()):
        yy = y - line - (g + 0.7) * step
        sheet.fill([[x, yy - 1.2], [x + 6.0, yy - 1.2], [x + 6.0, yy + 1.2], [x, yy + 1.2]], color, hatch, edge=_INK,
                   zorder=5)
        sheet.text((x + 8.0, yy), kind.replace("_", " "), size=_TABLE_FONT, va="center")
        room.boxes.append((x - 0.5, x + 8.5 + len(kind) * _CHAR * _TABLE_FONT / _FONT_SIZE, yy - line / 2, yy + line / 2))
    return y - line - (len(kinds) + 0.2) * step


def _station(wing: "Wing", span_fraction: float) -> tuple[onp.ndarray, onp.ndarray, float]:
    """The leading edge (3,) of the section at a span fraction, its direction along the chord (3,), and its chord [m]."""
    polygon, frame = wing.section_at(span_fraction)
    pose = frame._pose(None)
    axes = onp.eye(3) if pose.axes is None else onp.asarray(pose.axes, dtype=float)
    u = onp.asarray(polygon.coordinates, dtype=float)[:, 0]
    return onp.asarray(pose.xyz, dtype=float), axes[:, 0], float(u.max() - u.min())


def _incidence(wing: "Wing", span_fraction: float) -> float:
    """
    The angle of the chord line of the section at a span fraction to the plane z = 0 of the wing's axes, measured in the
    section's plane [degrees], positive with the leading edge up: what a builder measures there on a flat board (as an
    `IncidenceGauge`'s `angle_deg`).
    """
    _, frame = wing.section_at(span_fraction)
    pose = frame._pose(None)
    axes = onp.eye(3) if pose.axes is None else onp.asarray(pose.axes, dtype=float)
    return float(onp.degrees(onp.arctan2(-axes[2, 0], axes[2, 2]))) + 0.0


def _airfoil_at(wing: "Wing", fractions: onp.ndarray, span_fraction: float) -> str:
    """The airfoil of the section at a span fraction: a cross-section's, or "<a> to <b>" between two that differ."""
    names = [x.airfoil.name if x.airfoil is not None else "" for x in wing.xsecs]
    i = int(onp.clip(onp.searchsorted(fractions, span_fraction, side="right") - 1, 0, len(names) - 2))
    if abs(span_fraction - fractions[i]) < 1e-12 or names[i] == names[i + 1]:
        return names[i]
    if abs(span_fraction - fractions[i + 1]) < 1e-12:
        return names[i + 1]
    return f"{names[i]} to {names[i + 1]}"


def _xsec_fractions(wing: "Wing") -> onp.ndarray:
    """The span fractions of the wing's cross-sections (see `Wing.section_at()`)."""
    spans = onp.asarray(wing.span(per_section=True), dtype=float).ravel()
    return onp.concatenate([[0.0], onp.cumsum(spans) / onp.sum(spans)])


def _rib_number(name: str) -> int | None:
    import re

    found = re.search(r"\brib (\d+)", name)
    return None if found is None else int(found[1])


def _box(xy: _Point, text: str, size: float, ha: str, va: str, rotation: float = 0.0) -> tuple[float, ...]:
    """
    The box (x0, x1, y0, y1) [mm] that a line of monospaced text takes, padded, as `Sheet.text()` draws it; turned by 90
    degrees (`rotation`), as with rotation_mode="anchor".
    """
    w, h = len(text) * _CHAR * size / _FONT_SIZE, _LINE * size / _FONT_SIZE
    x, y = float(xy[0]), float(xy[1])
    if rotation:  # Along +y; its "up" is -x
        y0 = {"left": y, "center": y - w / 2, "right": y - w}[ha]
        x0 = {"top": x, "center": x - h / 2}.get(va, x - 0.85 * h)
        return x0 - 0.4, x0 + h + 0.4, y0 - 0.4, y0 + w + 0.4
    x0 = {"left": x, "center": x - w / 2, "right": x - w}[ha]
    y0 = {"bottom": y - 0.15 * h, "baseline": y - 0.25 * h, "top": y - h}.get(va, y - h / 2)
    return x0 - 0.4, x0 + w + 0.4, y0, y0 + h


class _Room:
    """What a sheet's texts and lines take [mm], to place more texts clear of them."""

    def __init__(self, sheet: Sheet, area: tuple[float, float, float, float] | None = None):
        self.sheet = sheet
        self.area = sheet.content if area is None else area  # (left, bottom, right, top)
        self.boxes: list[tuple[float, ...]] = []
        self.points = onp.zeros((0, 2))

    def lines(self, *polylines: Any) -> None:
        self.points = onp.concatenate([self.points, *[_sampled(p) for p in polylines if len(p) > 1]])

    def free(self, box: tuple[float, ...]) -> bool:
        left, bottom, right, top = self.area
        if box[0] < left or box[1] > right or box[2] < bottom or box[3] > top:
            return False
        p = self.points
        if len(p) and ((box[0] < p[:, 0]) & (p[:, 0] < box[1]) & (box[2] < p[:, 1]) & (p[:, 1] < box[3])).any():
            return False
        return not any(b[0] < box[1] and box[0] < b[1] and b[2] < box[3] and box[2] < b[3] for b in self.boxes)

    def clear(self, polyline: Any) -> bool:
        """Whether a line crosses none of the texts' boxes."""
        p = _sampled(polyline)
        return not any(((b[0] < p[:, 0]) & (p[:, 0] < b[1]) & (b[2] < p[:, 1]) & (p[:, 1] < b[3])).any()
                       for b in self.boxes)

    def text(self, places: Sequence[_Point], s: str, size: float = _FONT_SIZE, ha: str = "center",
             va: str = "center", rotation: float = 0.0, leader: Any = None, **kwargs: Any) -> "Artist | None":
        """
        `s` at the first of `places` where it is clear (and the line `leader(place)` returns, if given, crosses no
        text); None if none is. A leader is drawn gray and taken.
        """
        for xy in places:
            box = _box(xy, s, size, ha, va, rotation)
            line = None if leader is None else leader(xy)
            if self.free(box) and (line is None or self.clear(line)):
                if line is not None:
                    self.sheet.line(line, color=_DIM, lw=self.sheet.lw("thin"), zorder=14)
                    self.lines(line)
                self.boxes.append(box)
                extra = {"rotation": rotation, "rotation_mode": "anchor"} if rotation else {}
                return self.sheet.text(xy, s, size=size, ha=ha, va=va, **extra, **kwargs)
        return None

    def table(self, xy: _Point, rows: Sequence[str], title: str = "", size: float = _TABLE_FONT) -> float:
        """As `Sheet.table()`, taking its room; returns the bottom [mm]."""
        x, y = xy
        line = _LINE * size / _FONT_SIZE
        for k, row in enumerate([title, *rows] if title else rows):
            if row:
                self.sheet.text((x, y), row, size=size, va="top", weight="bold" if title and k == 0 else "normal")
                self.boxes.append(_box((x, y), row, size, "left", "top"))
            y -= line
        return y


def _rows(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    """Rows of a table as lines of monospaced text, each column as wide as its widest cell, numbers to the right."""
    cells = [[str(h) for h in header]] + [["" if c is None else str(c) for c in row] for row in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
    numeric = [all(_is_number(r[i]) for r in cells[1:] if r[i]) for i in range(len(header))]
    return ["  ".join(c.rjust(w) if n else c.ljust(w) for c, w, n in zip(r, widths, numeric)).rstrip() for r in cells]


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def _paged(package: DrawingPackage, title: str, header: Sequence[str], rows: Sequence[Sequence[Any]],
           paper: _Paper | None, footer: Sequence[str] = (), style: DrawingStyle | None = None,
           units: str | None = None) -> list[Sheet]:
    """
    A table on as many sheets as it takes, its header on each, `footer` lines after its last row; in `style` (default:
    the package's), its title block's UNITS field `units` if given.
    """
    lines = _rows(header, rows)
    sheets: list[Sheet] = []
    rest = list(lines[1:]) + ["", *footer]
    while True:
        sheet = Sheet(paper or package.paper, title=title, design_id=package.design_id, style=style or package.style)
        if units is not None:
            sheet.title_block.units = units
        left, bottom, right, top = sheet.content
        room = _Room(sheet)
        n = max(int((top - bottom) / (_LINE * _TABLE_FONT / _FONT_SIZE)) - 3, 1)
        chunk, rest = rest[:n], rest[n:]
        room.table((left, top), [lines[0], *chunk], title=title + (" (CONTINUED)" if sheets else ""))
        sheets.append(sheet)
        if not rest:
            return sheets


class _Tiles:
    """
    A drawing larger than a sheet, at its scale, on as many sheets as it takes: windows into it, stacked on each sheet,
    each window `_OVERLAP` into its neighbors, with registration marks (crosses) on a grid that each window's corners
    lie near, so that the tiles join; and each window named ("TILE 2 OF 6, COLUMN 2, ROW 1").
    """

    def __init__(self, extent: tuple[float, float, float, float], title: str, package: DrawingPackage,
                 paper: _Paper | None, occupied: Sequence[Any] = (), style: DrawingStyle | None = None):
        self.extent = extent  # (x0, y0, x1, y1) [mm] of the drawing, on paper
        self.title, self.package, self.paper = title, package, paper
        self.style = style or package.style  # Of its sheets
        self.bottom = 0.0  # The windows' lowest edge on the sheets [mm], once drawn
        self.occupied = list(occupied)  # Lines of the drawing [mm]: a window that shows none of them is left out

    def sheets(self, draw: Any) -> list[tuple[Sheet, list]]:
        """
        Draw on the sheets: `draw(sheet, shift, marks, window)` draws the drawing moved by `shift` (2,) [mm], its texts
        clear of the boxes (x0, x1, y0, y1) [mm] `marks` of the registration marks; each `window` (x0, x1, y0, y1) shows
        its part (it may leave out what lies outside it). Returns
        each sheet with its windows: (shift, window (x0, x1, y0, y1)).
        """
        x0, y0, x1, y1 = self.extent
        probe = Sheet(self.paper or self.package.paper, design_id="")
        left, bottom, right, top = probe.content
        probe.close()
        top -= 2 * _LINE  # For the windows' names
        self.bottom = bottom  # The check scale and the note are in the band below
        name_room = _LINE + 1.0
        width, height = right - left, top - bottom
        w_draw, h_draw = x1 - x0, y1 - y0
        nx = 1 if w_draw <= width else int(onp.ceil((w_draw - _OVERLAP) / (width - _OVERLAP)))
        h_window = min(h_draw, height - name_room)
        ny = 1 if h_draw <= h_window else int(onp.ceil((h_draw - _OVERLAP) / (h_window - _OVERLAP)))
        w_window = min(w_draw, width)
        step = (w_window - _OVERLAP if nx > 1 else w_window, h_window - _OVERLAP if ny > 1 else h_window)
        marks = self._marks(nx, ny, step, w_window, h_window)
        per_sheet = max(int((height + 4.0) // (h_window + name_room + 4.0)), 1)
        windows = [(i, j) for j in range(ny) for i in range(nx) if self._shows_something(i, j, step, w_window, h_window)]
        out = []
        r = _REGISTRATION / 2 + 0.5
        for start in range(0, len(windows), per_sheet):
            sheet = Sheet(self.paper or self.package.paper, title=self.title, design_id=self.package.design_id,
                          style=self.style)
            placed = []
            for k, (i, j) in enumerate(windows[start : start + per_sheet]):
                wx0 = left
                wy1 = top - k * (h_window + name_room + 4.0) - name_room
                window = (wx0, wx0 + w_window, wy1 - h_window, wy1)
                # The drawing's point (x0 + i step, y1 - j step) at the window's upper left corner
                shift = onp.array([wx0 - (x0 + i * step[0]), wy1 - (y1 - j * step[1])])
                before = set(sheet.ax.get_children())
                draw(sheet, shift, [(x - r, x + r, y - r, y + r) for x, y in marks + shift], window)
                for c in marks + shift:
                    for d in ([_REGISTRATION / 2, 0], [0, _REGISTRATION / 2]):
                        sheet.line([c - d, c + d], color=_INK, lw=sheet.lw("thin"), zorder=30)
                self._clip(sheet, before, window)
                n = start + k + 1
                name = f"TILE {n} OF {len(windows)}, COLUMN {i + 1}, ROW {j + 1}" if len(windows) > 1 else ""
                if name:
                    sheet.text((wx0, wy1 + 1.0), name, size=_TABLE_FONT, va="bottom", weight="bold")
                sheet.rectangle((window[0], window[2]), (window[1], window[3]), color=_DIM)
                placed.append((shift, window))
            self._check_scale(sheet)
            sheet._windows = [w for _, w in placed]
            out.append((sheet, placed))
        return out

    def _shows_something(self, i: int, j: int, step: tuple[float, float], w_window: float, h_window: float) -> bool:
        """Whether the window in column i, row j shows a point of the drawing's `occupied` lines (all, without them)."""
        if not self.occupied:
            return True
        x0, _, _, y1 = self.extent
        window = (x0 + i * step[0], x0 + i * step[0] + w_window, y1 - j * step[1] - h_window, y1 - j * step[1])
        return any(_shows(_sampled(line, 1.0), window) for line in self.occupied)

    @staticmethod
    def _check_scale(sheet: Sheet) -> None:
        """
        A check of the print's scale in the band left of the title block: a 20 mm square and a 100 mm bar, in mm on the
        paper, so that a print scaled to fit the page shows it.
        """
        unit, per_mm = sheet.style.unit, (1e-3 if sheet.style.unit == "m" else 1.0)  # In the drawing's unit
        square, bar = f"{_CHECK_SQUARE * per_mm:g} {unit}", f"{_CHECK_BAR * per_mm:g} {unit}"
        x, y = sheet.margin + 4.0, sheet.margin + 2.0
        sheet.rectangle((x, y), (x + _CHECK_SQUARE, y + _CHECK_SQUARE), lw=sheet.lw("thin"))
        sheet.text((x + _CHECK_SQUARE / 2, y + _CHECK_SQUARE / 2), square, size=_TABLE_FONT, ha="center", va="center")
        x_bar, y_bar = x + _CHECK_SQUARE + 6.0, sheet.margin + 18.0
        sheet.line([[x_bar, y_bar], [x_bar + _CHECK_BAR, y_bar]], lw=sheet.lw("thin"))
        for tick in (0.0, _CHECK_BAR / 2, _CHECK_BAR):
            sheet.line([[x_bar + tick, y_bar - 1.5], [x_bar + tick, y_bar + 1.5]], lw=sheet.lw("thin"))
        sheet.text((x_bar, y_bar + 2.0), f"CHECK: {bar} AND A {square} SQUARE ON PAPER; PRINT AT 100%", size=_TABLE_FONT,
                   va="bottom")

    def _marks(self, nx: int, ny: int, step: tuple[float, float], w_window: float, h_window: float) -> onp.ndarray:
        """
        The registration marks' centers in the drawing (n, 2) [mm]: two in the middle of each overlap of two windows,
        `_OVERLAP / 2` from its ends, so that both windows show them whole.
        """
        x0, _, _, y1 = self.extent
        half = _OVERLAP / 2
        points = []
        for i in range(1, nx):  # Between columns i - 1 and i
            for j in range(ny):
                points += [(x0 + i * step[0] + half, y1 - j * step[1] - d) for d in (half, h_window - half)]
        for j in range(1, ny):  # Between rows j - 1 and j
            for i in range(nx):
                points += [(x0 + i * step[0] + d, y1 - j * step[1] - half) for d in (half, w_window - half)]
        return onp.array(sorted(set(points)), dtype=float).reshape(-1, 2)

    @staticmethod
    def _clip(sheet: Sheet, before: set, window: tuple[float, ...]) -> None:
        """Clip what was drawn since `before` to the window; hide its texts that do not lie wholly inside."""
        import matplotlib.patches as mpatches
        import matplotlib.text

        clip = mpatches.Rectangle((window[0], window[2]), window[1] - window[0], window[3] - window[2],
                                  transform=sheet.ax.transData, fc="none", ec="none")
        for artist in sheet.ax.get_children():
            if artist in before:
                continue
            if isinstance(artist, matplotlib.text.Text):
                box = _box(onp.asarray(artist.get_position(), dtype=float), artist.get_text(), float(artist.get_fontsize()),
                           artist.get_horizontalalignment(), artist.get_verticalalignment(), artist.get_rotation())
                if box[0] < window[0] or box[1] > window[1] or box[2] < window[2] or box[3] > window[3]:
                    artist.set_visible(False)
            artist.set_clip_path(clip)


def _meets(points: onp.ndarray, window: tuple[float, ...]) -> bool:
    """Whether the box of points (n, 2) [mm] meets a window (x0, x1, y0, y1) [mm]."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    return bool(lo[0] <= window[1] and window[0] <= hi[0] and lo[1] <= window[3] and window[2] <= hi[1])


def _shows(ring: onp.ndarray, window: tuple[float, ...]) -> bool:
    """Whether a window (x0, x1, y0, y1) [mm] shows a point of the outline `ring` (n, 2) [mm]."""
    inside = (window[0] <= ring[:, 0]) & (ring[:, 0] <= window[1]) & (window[2] <= ring[:, 1]) & (ring[:, 1] <= window[3])
    return bool(inside.any())


class WingPlan:
    """
    The plan of a wing (seen from above, its leading edge up, one half of a symmetric wing): its outline, the ribs of its
    structure (`mfg.WingStructure`) at their stations with their numbers, the spar caps' and spars' center lines, the
    edge stock, the spars at a hinge (their middles), and its control surfaces' hinge lines; dimensioned: its span (of one half), its root and tip chords,
    and each rib's station (its leading edge's y from the root, from `Wing.section_at()`), also in a table with each
    station's span fraction and chord. Dimensions are kept as data in `dimensions`.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    wing : str | Wing
        The wing, by its name in the package's airplane, or itself.
    paper : str | None
        The paper (default: the package's).
    scale : float | None
        The drafting scale 1:n (default: the largest that fits).
    """

    def __init__(self, wing: "str | Wing", paper: _Paper | None = None, scale: float | None = None):
        self.wing = wing
        self.paper = paper
        self.scale = scale
        self.dimensions: list[Dimension] = []

    def sheets(self, package: DrawingPackage) -> list[Sheet]:
        wing = _wing_of(package.airplane, self.wing)
        numbers_only(wing, f"The plan of the wing '{wing.name}'", wing._batch_shape())
        name = wing.name or "Wing"
        le, te = onp.asarray(wing._compute_points(0.0), dtype=float), onp.asarray(wing._compute_points(1.0), dtype=float)
        plan = onp.concatenate([le, te])[:, :2]
        u = package.style.for_size(float(onp.ptp(plan, axis=0).max()))  # By the half drawn
        sheet = Sheet(self.paper or package.paper, title=f"WING PLAN: {name.upper()}", design_id=package.design_id,
                      style=u)
        left, bottom, right, top = sheet.content
        structure = _structure_of(wing)
        ribs = [(f, item) for item in (structure.items if structure is not None else []) if hasattr(item, "stations")
                for f in item.stations]
        stations = [(r + 1, f, *_station(wing, f)) for r, (f, item) in enumerate(ribs)]
        root = int(onp.argmin(onp.abs(le[:, 1])))
        fractions = _xsec_fractions(wing)
        rows = []
        for n, f, p, _, c in stations:
            rows.append([n, f"{f:.4f}",
                         u.text(p[0] - le[root, 0]), u.text(abs(p[1] - le[root, 1])),
                         f"{u.text(c)}", f"{_incidence(wing, f):.2f}", _airfoil_at(wing, fractions, f)])
        table = _rows(["RIB", "SPAN FRACTION", "LE x", "LE y", "CHORD", "INCIDENCE", "AIRFOIL"], rows)
        table_height = (len(table) + 2) * _LINE * _TABLE_FONT / _FONT_SIZE
        outline = onp.concatenate([le, te[::-1], le[:1]])
        lo, hi = outline.min(axis=0), outline.max(axis=0)
        room_x, room_y = right - left - 60.0, top - bottom - table_height - 60.0
        n = self.scale or _fit((1000 * (hi[1] - lo[1]), 1000 * (hi[0] - lo[0])), (room_x, room_y))
        k = 1000 / n
        sheet.scale = sheet.title_block.scale = _scale_text(n)
        view = _plan_view(n, (left + 30.0 - lo[1] * k, top - 22.0 + lo[0] * k))
        self.view = view
        room = _Room(sheet)
        drawn = view(outline)
        sheet.line(drawn, lw=sheet.lw("heavy"), zorder=12)
        room.lines(drawn)
        dims: list[Dimension] = []

        ### The parts' areas seen from above in their kinds' colors, each where it is seen: the structure's over its
        ### skin's (a cover, drawn under it), not the film (which covers all); the control surfaces' under them
        style = u
        kinds: dict[str, tuple[str | None, str | None]] = {}
        for polygon, color in _control_surface_areas(wing, style):
            sheet.fill(view(polygon), color, zorder=2)
            kinds.setdefault("control_surface", (color, None))
        volumes = _volumes_of(wing)
        parts = [v for v in volumes if v.group not in (None, "film", "skin")]
        covers = [v for v in volumes if v.group == "skin"]
        under, scene = _part_scene(covers, view, style), _part_scene(parts, view, style)
        for z, drawn_scene in ((2.5, under), (3, scene)):
            if drawn_scene is not None:
                _fill_scene(sheet, _scene_fills(drawn_scene, style), z)
        for volume in covers + parts:
            kinds.setdefault(str(volume.group), (style.color(volume.group), None))

        ### The ribs (both faces, where seen; with `hidden_lines`, dashed where other parts hide them), spar caps,
        ### spars and edge stock (their center lines)
        numbers: dict[int, list[onp.ndarray]] = {}
        for volume in volumes:
            group = volume.group
            if group == "rib":
                b = next(j for j, v in enumerate(parts) if v is volume)
                for face in _faces(volume):
                    seen, hidden = scene.lines_on(b, _segments(face))
                    _draw_pieces(sheet, seen, sheet.lw("thin"), 10)
                    if style.hidden_lines:
                        _draw_pieces(sheet, _dashed(hidden, list(seen)), sheet.lw("thin"), 9.9, dashed=True)
                    room.lines(view(face))
                number = _rib_number(volume.name)
                if number is not None:
                    numbers.setdefault(number, []).append(view(_faces(volume)[0]))
            elif group in ("spar_cap", "spar", "leading_edge", "trailing_edge", "hinge_spar"):
                shape = volume._get_shape()
                line = shape.sections.mean(axis=1) if group == "hinge_spar" else shape.path  # A sheet's: its middle
                path = view(_in_axes(volume, onp.asarray(line, dtype=float)))
                sheet.line(path, color=_INK, lw=sheet.lw("thin"), ls=_CENTER, zorder=11)
                room.lines(path)
        top_edge = view(lo)[1]

        ### The span above, the chords at the root and tip
        root, tip = int(onp.argmin(onp.abs(le[:, 1]))), int(onp.argmax(onp.abs(le[:, 1])))
        span = abs(float(le[tip, 1] - le[root, 1]))
        at = top_edge + 16.0
        a, b = view(le[root]), view(le[tip])
        sheet.dimension(a, b, at, f"{u.text(span)}", "x")
        room.boxes.append(_box(((a[0] + b[0]) / 2, at + 0.8), f"{u.text(span)}", _FONT_SIZE, "center", "bottom"))
        room.lines([a, [a[0], at + 1.5]], [b, [b[0], at + 1.5]], [[a[0], at], [b[0], at]])
        dims.append(Dimension(f"{name}: span of one half" if wing.symmetric else f"{name}: span", u.value(span),
                              u.unit, f"Wing '{name}': y extent of the leading edges", "plan"))
        for j, which, side in [(root, "root", -1.0), (tip, "tip", 1.0)]:
            chord = float(_numbers(wing.xsecs[j].chord, f"a chord of '{name}'", 0))
            a, b = view(le[j]), view(te[j])
            x_line = (min(a[0], b[0]) - 8.0) if side < 0 else (max(a[0], b[0]) + 8.0)
            label = f"{u.text(chord)}"
            sheet.dimension(a, b, x_line, label, "y")
            mid = (a[1] + b[1]) / 2
            room.boxes.append((x_line - 4.0 - len(label) * _CHAR, x_line + 4.0 + len(label) * _CHAR,
                               mid - len(label) * _CHAR, mid + len(label) * _CHAR))
            room.lines([a, [x_line, a[1]]], [b, [x_line, b[1]]])
            dims.append(Dimension(f"{name}: {which} chord", u.value(chord), u.unit,
                                  f"Wing '{name}'.xsecs[{j}].chord", "plan"))

        ### The ribs' numbers above the leading edge, their stations below the trailing edge
        for number, faces in sorted(numbers.items()):
            x = float(onp.mean(onp.concatenate(faces)[:, 0]))
            room.text([(x + dx, top_edge + 2.5 + 3.0 * row) for row in range(4) for dx in (0.0, 2.5, -2.5)],
                      str(number), size=_TABLE_FONT, va="bottom")
        base = view(onp.array([hi[0], 0, 0]))[1] - 4.0
        for number, f, origin, along, chord in stations:
            trailing = view(origin + chord * along)
            y = abs(float(origin[1] - le[root, 1]))
            label = f"{u.text(y)}"
            places = [(trailing[0], base - 2.0 - row * (len(label) * _CHAR + 2.0)) for row in range(5)]
            room.text(places, label, size=_TABLE_FONT, ha="right", va="center", rotation=90,
                      leader=lambda xy, t=trailing: onp.array([t - [0, _GAP], [t[0], xy[1] + 1.0]]))
            dims.append(Dimension(f"{name}: rib {number} station", u.value(y), u.unit,
                                  f"Wing '{name}'.section_at({f:g}): y of its leading edge from the root", "plan"))
            dims.append(Dimension(f"{name}: rib {number} leading edge x", u.value(origin[0] - le[root, 0]), u.unit,
                                  f"Wing '{name}'.section_at({f:g}): x of its leading edge from the root's", "table"))
            dims.append(Dimension(f"{name}: rib {number} incidence", round(_incidence(wing, f), 2), "deg",
                                  f"Wing '{name}'.section_at({f:g}): its chord's angle to the board, in its plane", "table"))

        ### The control surfaces' hinge lines, their names where they fit (and in the notes)
        hinges = []
        for i, xsec in enumerate(wing.xsecs[:-1]):
            for surface in xsec.control_surfaces:
                if not surface.trailing_edge:
                    continue
                hinge = onp.asarray(wing._compute_points(float(surface.hinge_point)), dtype=float)[i : i + 2]
                line = view(hinge)
                sheet.line(line, lw=sheet.lw("thin"), ls=_HIDDEN, zorder=11)
                room.lines(line)
                middle = (line[0] + line[1]) / 2
                aft = view(te[i : i + 2]).mean(axis=0) - middle
                room.text([middle + aft * s + [dx, 0] for s in (0.5, 0.3, 0.7) for dx in (0, -10, 10, -20, 20)],
                          surface.name, size=_TABLE_FONT)
                hinges.append(f"{surface.name}: HINGE AT {surface.hinge_point:g} OF THE CHORD, XSECS {i} TO {i + 1}.")

        ### The table of stations, the notes and the key
        y_table = bottom + table_height
        room.table((left, y_table), table[1:], title=table[0] + f"   ({u.unit}, deg)")
        notes = ["SEEN FROM ABOVE, LEADING EDGE UP" + (", ONE HALF." if wing.symmetric else "."),
                 "STATIONS: x AND y OF THE LEADING EDGE FROM THE",
                 "ROOT'S LEADING EDGE (WING AXES).",
                 "RIBS AT BOTH FACES. CENTER LINES (DASH-DOT):",
                 "SPAR CAPS, SPARS, EDGE STOCK. HINGES DASHED.", *hinges]
        width = max(len(r) for r in table + [table[0] + f"   ({u.unit}, deg)"]) * _CHAR * _TABLE_FONT / _FONT_SIZE
        room.table((left + width + 10.0, y_table), notes)
        x_key = left + width + 10.0 + max(len(r) for r in notes) * _CHAR * _TABLE_FONT / _FONT_SIZE + 10.0
        _key(sheet, room, (x_key, y_table), "KEY (SEEN FROM ABOVE)", kinds)
        sheet.scale_bar((sheet.margin + 4, sheet.margin + 6 + 3 * _LINE), n, 50.0)
        self.dimensions = sheet.dimensions = dims
        return [sheet]


class PartsAtScale:
    """
    The flat parts of a group (such as "rib") at 1:`scale` (1:1 by default, to cut or to trace), as `mfg.nest()`
    nests them on the sheets of each stock as sold: each sheet's outline, the parts' outlines and holes (black), their
    marks (gray), each part's name on it (where it fits), and its grain as an arrow. A sheet larger than
    the paper is tiled, with registration marks. Each part as drawn is kept in `drawn`: (the index of its sheet in this
    source's sheets, its name, its outline on that sheet [mm], and the window (x0, x1, y0, y1) [mm] that shows it, in
    part); its size in `dimensions`.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    group : str | None
        The parts' group (`Volume.group`); None: all flat parts.
    scale : float
        The drafting scale 1:n.
    gap : float
        Between parts, as for `mfg.nest()` [m].
    paper : str | None
        The paper (default: the package's).
    """

    def __init__(self, group: str | None = "rib", scale: float = 1, gap: float = 0.5e-3, paper: _Paper | None = None,
                 airplane: "Airplane | None" = None):
        self.group = group
        self.scale = scale
        self.gap = gap
        self.paper = paper
        self.airplane = airplane
        self.drawn: list[tuple[int, str, onp.ndarray, tuple[float, ...]]] = []
        self.dimensions: list[Dimension] = []

    def sheets(self, package: DrawingPackage) -> list[Sheet]:
        from aerosandbox.geometry.part_shapes import Extrusion, FormedSheet
        from aerosandbox.manufacturing.outputs.cut_files import nest

        airplane = self.airplane if self.airplane is not None else package.airplane
        if airplane is None:
            raise ValueError("Give `PartsAtScale` an airplane, or the package one.")
        volumes = [v for v in airplane.volumes if self.group is None or v.group == self.group]
        volumes = [v for v in volumes if isinstance(v._get_shape(), (Extrusion, FormedSheet)) and v.stock is not None]
        stocks: list = []
        for v in volumes:
            if not any(v.stock is s or v.stock == s for s in stocks):
                stocks.append(v.stock)
        from aerosandbox.manufacturing.outputs.cad import _names

        kinds = {name: v for name, v in zip(_names(volumes), volumes)}  # As `mfg.nest()` names them
        out: list[Sheet] = []
        self.drawn, self.dimensions = [], []
        k = 1000 / self.scale
        what = (self.group or "flat part").replace("_", " ").upper()
        for stock in stocks:
            nested = nest(volumes, stock, gap=self.gap)
            for s, stock_sheet in enumerate(nested):
                length, width = (k * x for x in stock_sheet.size)
                title = f"{what}S AT {_scale_text(self.scale)}, {stock.name.upper()}"
                u = package.style.for_size(max(float(onp.ptp(p.outline, axis=0).max()) for p in stock_sheet.parts))
                tiles = _Tiles((0.0, 0.0, length, width), title, package, self.paper,
                               [k * p.outline for p in stock_sheet.parts], style=u)  # In the units of its parts

                keyed: list[tuple[int, str]] = []
                fills = {p.name: (u.color(getattr(kinds.get(p.name), "group", None), p.name),
                                  u.pattern(stock) if u.material(stock) == "wood" and stock.grain is not None else None)
                         for p in stock_sheet.parts}

                def draw(sheet: Sheet, shift: onp.ndarray, marks: list, window: tuple, stock_sheet=stock_sheet,
                         length=length, width=width, keyed=keyed, fills=fills) -> None:
                    keyed[:] = self._draw(sheet, shift, marks, stock_sheet, length, width, k, fills, window)

                tiled = tiles.sheets(draw)
                for sheet, windows in tiled:
                    sheet.scale = sheet.title_block.scale = _scale_text(self.scale)
                    for shift, window in windows:
                        for part in stock_sheet.parts:
                            ring = k * part.outline + shift
                            if _shows(ring, window):
                                self.drawn.append((len(out), part.name, ring, window))
                    lines = " AND AS FINE LINES" if any(h for _, h in fills.values()) else ""
                    grain = "" if stock.grain is None else f" GRAIN ALONG THE SHEET'S {stock.grain.upper()}, AS ARROWS{lines}."
                    left, bottom = sheet.content[0], tiles.bottom + 1.0
                    size = " x ".join(u.text(x) for x in stock_sheet.size)
                    sheet.text((left, bottom - 2.0), f"STOCK SHEET {s + 1} OF {len(nested)}, {size} {u.unit} AS SOLD; "
                               f"PARTS AS NESTED BY mfg.nest() WITH A {u.text(self.gap, fine=True)} {u.unit} GAP.{grain}",
                               size=_TABLE_FONT, va="top")
                    out.append(sheet)
                if keyed:
                    out += self._key(package, tiled[-1], keyed, title, s, len(nested), tiles.bottom, u)
                for part in stock_sheet.parts:
                    shape = part.shape
                    size = onp.ptp(onp.asarray(shape.outline, dtype=float), axis=0)
                    self.dimensions.append(Dimension(f"{part.name}: length", u.value(size[0]), u.unit,
                                                     f"the outline of '{part.name}' along its u", "parts"))
                    self.dimensions.append(Dimension(f"{part.name}: height", u.value(size[1]), u.unit,
                                                     f"the outline of '{part.name}' along its v", "parts"))
        return out

    def _key(self, package: DrawingPackage, last: tuple[Sheet, list], keyed: list[tuple[int, str]], title: str,
             s: int, n: int, floor: float, style: DrawingStyle) -> list[Sheet]:
        """The key of the parts numbered on a stock sheet's tiles: below the last tile's windows, or on a sheet of its own."""
        size = _TABLE_FONT
        rows = [f"{number:>3}  {name}" for number, name in keyed]
        sheet, windows = last
        left, bottom, right, _ = sheet.content
        column = (max(len(r) for r in rows) + 4) * _CHAR * size / _FONT_SIZE
        columns = max(int((right - left) // column), 1)
        height = (int(onp.ceil(len(rows) / columns)) + 1) * _LINE * size / _FONT_SIZE
        top = min(w[2] for _, w in windows) - 5.0
        new = []
        if top - height < floor + 1.0:
            sheet = Sheet(self.paper or package.paper, title=title, design_id=package.design_id, style=style)
            sheet.scale = sheet.title_block.scale = _scale_text(self.scale)
            top = sheet.content[3]
            _Tiles._check_scale(sheet)
            new.append(sheet)
        room = _Room(sheet)
        per = int(onp.ceil(len(rows) / columns))
        for c in range(columns):
            chunk = rows[c * per : (c + 1) * per]
            if chunk:
                room.table((left + c * column, top), chunk,
                           title=f"KEY OF STOCK SHEET {s + 1} OF {n} (PARTS TOO SMALL FOR THEIR NAMES)" if c == 0 else " ")
        return new

    @staticmethod
    def _draw(sheet: Sheet, shift: onp.ndarray, marks: list, stock_sheet: Any, length: float, width: float,
              k: float, fills: dict[str, tuple[str | None, str | None]], window: tuple) -> list[tuple[int, str]]:
        """
        Draw a stock sheet's parts moved by `shift`, each in its fill, and for wood, its grain as fine lines (`fills`:
        {name: (fill, hatch)}), their texts clear of `marks`, the outlines of those that meet the `window` only; returns
        the parts numbered.
        """
        import shapely
        from shapely.ops import polylabel

        sheet.rectangle(shift, shift + [length, width], color=_DIM)
        room = _Room(sheet, (-1e9, -1e9, 1e9, 1e9))
        room.boxes += list(marks)
        for part in stock_sheet.parts:
            if not _meets(k * part.outline + shift, window):
                continue
            color, _ = fills.get(part.name, (None, None))
            grain = onp.abs(onp.asarray(part.grain, dtype=float))
            hatch = fills.get(part.name, (None, None))[1] and ("-" if grain[0] >= grain[1] else "|")
            sheet.fill(k * part.outline + shift, color, hatch, zorder=3)
            for hole in part.holes:
                sheet.fill(k * hole + shift, "white", zorder=3.5)
            for ring in [part.outline, *part.holes]:
                points = k * ring + shift
                sheet.line(onp.concatenate([points, points[:1]]), lw=sheet.lw("thin"))
            for mark in part.marks:
                sheet.line(k * mark + shift, color=_DIM, lw=sheet.lw("thin"))
        keyed = []
        for number, part in enumerate(stock_sheet.parts, start=1):
            polygon = shapely.Polygon(k * part.outline + shift, [k * h + shift for h in part.holes])
            inner = polygon.buffer(-0.6)
            spot = polygon.point_on_surface() if inner.is_empty else polylabel(inner, tolerance=0.2)
            places = [(spot.x + dx, spot.y + dy) for dy in (0.0, -3.0, 3.0) for dx in (0.0, -6.0, 6.0, -12.0, 12.0)]
            placed = None
            for label, size in ((part.name, _TABLE_FONT), (part.name, 4.5), (str(number), 4.5)):
                for xy in places:
                    box = _box(xy, label, size, "center", "center")
                    if inner.contains(shapely.box(box[0], box[2], box[1], box[3])) and room.free(box):
                        sheet.text(xy, label, size=size, ha="center", va="center")
                        room.boxes.append(box)
                        placed = (label, xy)
                        break
                if placed is not None:
                    break
            if placed is None or placed[0] != part.name:
                keyed.append((number, part.name))
            if placed is None:  # Not even its number fits inside: beside it, with a leader
                c = onp.array([spot.x, spot.y])
                room.text([c + [dx, dy] for dy in (4.0, -4.0, 8.0, -8.0) for dx in (0.0, 5.0, -5.0)], str(number),
                          size=4.5, leader=lambda xy, c=c: onp.array([c, xy]))
            center = onp.array(placed[1]) if placed is not None else onp.array([spot.x, spot.y])
            grain = onp.asarray(part.grain, dtype=float)
            if onp.linalg.norm(grain) > 0:
                grain = grain / onp.linalg.norm(grain)
                arrow = min(10.0, 0.6 * float(onp.sqrt(max(polygon.area, 0.0))))
                for c in [center - [0, s] for s in (2.5, -2.5, 4.0, -4.0, 6.0, -6.0)]:
                    a, b = c - grain * arrow / 2, c + grain * arrow / 2
                    if arrow > 3 and inner.contains(shapely.LineString([a, b]).buffer(1.0)) and room.free(
                            (min(a[0], b[0]) - 1, max(a[0], b[0]) + 1, min(a[1], b[1]) - 1, max(a[1], b[1]) + 1)):
                        sheet.line([a, b], color=_DIM, lw=sheet.lw("thin"))
                        sheet._arrowhead(b, grain)
                        sheet._arrowhead(a, -grain)
                        room.boxes.append((min(a[0], b[0]) - 1, max(a[0], b[0]) + 1, min(a[1], b[1]) - 1,
                                           max(a[1], b[1]) + 1))
                        break
        return keyed


def _slice(points: onp.ndarray, faces: onp.ndarray, origin: onp.ndarray, axes: onp.ndarray) -> Any:
    """
    The section of a closed triangle mesh by the plane through `origin` normal to `axes[:, 1]`, as a shapely geometry in
    the plane's (u, v) = (axes[:, 0], axes[:, 2]) [m], holes by the even-odd rule.
    """
    import shapely
    from shapely.ops import linemerge

    d = (points - origin) @ axes[:, 1]
    scale = float(onp.ptp(points, axis=0).max()) + 1e-300
    d = onp.where(onp.abs(d) < 1e-12 * scale, 1e-12 * scale, d)  # A point on the plane: just above it
    segments = []
    for face in faces:
        crossing = []
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            if (d[a] > 0) != (d[b] > 0):
                pa, pb, da, db = points[a], points[b], d[a], d[b]
                if tuple(pa) > tuple(pb):  # The same point from either triangle of the edge
                    pa, pb, da, db = pb, pa, db, da
                q = pa + da / (da - db) * (pb - pa)
                crossing.append(((q - origin) @ axes[:, 0], (q - origin) @ axes[:, 2]))
        if len(crossing) == 2:
            segments.append(shapely.LineString(crossing))
    if not segments:
        return shapely.Polygon()
    merged = linemerge(segments)
    lines = getattr(merged, "geoms", [merged])
    result = shapely.Polygon()
    for line in lines:
        if line.is_ring and len(line.coords) >= 4:
            result = result.symmetric_difference(shapely.Polygon(line.coords))
    return result


class SectionView:
    """
    A section of a wing at a span fraction, in the plane of `Wing.section_at()` there: the wing's outline, and the parts
    of its structure that the plane cuts (skins, films, spar caps, shear webs, edge stock, spars; ribs in the plane), each
    in its kind's color, hatched by its material (see `DrawingStyle`), with a key; dimensioned: the chord and the
    thickness of the section, and in a table each layer's stock and thickness (a spar cap's stack from
    `SparCap.thickness_at()`), from the layout's own numbers.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    wing : str | Wing
        The wing, by its name in the package's airplane, or itself.
    span_fraction : float
        Where (see `Wing.section_at()`).
    scale : float | None
        The drafting scale 1:n (default: the largest that fits).
    paper : str | None
        The paper (default: the package's).
    """

    def __init__(self, wing: "str | Wing", span_fraction: float = 0.5, scale: float | None = None,
                 paper: _Paper | None = None):
        self.wing = wing
        self.span_fraction = span_fraction
        self.scale = scale
        self.paper = paper
        self.dimensions: list[Dimension] = []
        self.cuts: dict[str, Any] = {}

    def sheets(self, package: DrawingPackage) -> list[Sheet]:
        import shapely

        wing = _wing_of(package.airplane, self.wing)
        name = wing.name or "Wing"
        f = float(self.span_fraction)
        numbers_only([wing, f], f"The section of the wing '{name}'", wing._batch_shape())
        polygon, frame = wing.section_at(f)
        pose = frame._pose(None)
        origin = onp.asarray(pose.xyz, dtype=float)
        axes = onp.eye(3) if pose.axes is None else onp.asarray(pose.axes, dtype=float)
        uv = onp.asarray(polygon.coordinates, dtype=float)
        chord = float(onp.ptp(uv[:, 0]))
        depth = float(onp.ptp(uv[:, 1]))
        u = package.style.for_size(max(chord, depth))  # By the section
        from aerosandbox.geometry.airfoil import Airfoil

        section = Airfoil(name="section", coordinates=(uv - [uv[:, 0].min(), 0]) / chord)
        samples = onp.linspace(0, 1, 101)  # As `Airfoil.max_thickness()`
        local = onp.asarray(section.local_thickness(samples), dtype=float)
        thickness, x_thickest = float(local.max()) * chord, float(samples[int(onp.argmax(local))])
        sheet = Sheet(self.paper or package.paper, title=f"SECTION OF {name.upper()} AT {f:g} SPAN",
                      design_id=package.design_id, style=u)
        left, bottom, right, top = sheet.content
        n = self.scale or _fit((chord * 1000, depth * 1000), (right - left - 40.0, (top - bottom) / 2 - 30.0))
        k = 1000 / n
        sheet.scale = sheet.title_block.scale = _scale_text(n)
        at = onp.array([left + 20.0 - uv[:, 0].min() * k, top - 25.0 - uv[:, 1].max() * k])
        drawn = at + k * uv
        room = _Room(sheet)

        ### The cut parts, by group
        cuts: dict[str, Any] = {}
        pieces: list[tuple[str, str, Any, Any]] = []  # Group, name, stock, cut of each part
        for volume in _volumes_of(wing):
            points, faces = volume.mesh()
            if len(points) == 0:
                continue
            d = (onp.asarray(points, dtype=float) - origin) @ axes[:, 1]
            if d.min() > 0 or d.max() < 0:
                continue
            cut = _slice(onp.asarray(points, dtype=float), onp.asarray(faces), origin, axes)
            if cut.is_empty or cut.area <= 0:
                continue
            group = volume.group or "part"
            cuts[group] = cut if group not in cuts else cuts[group].union(cut)
            pieces.append((group, volume.name, volume.stock, cut))
        self.cuts = cuts
        style = u
        materials: dict[str, dict[str | None, str | None]] = {}  # Of each group: its families and their hatches
        for group, part, stock, cut in pieces:  # Each in its kind's color, hatched by its material
            color, hatch = style.color(group, part), style.pattern(stock)
            materials.setdefault(group, {}).setdefault(style.material(stock), hatch)
            for piece in getattr(cut, "geoms", [cut]):
                if piece.geom_type != "Polygon":
                    continue
                sheet.fill(at + k * onp.asarray(piece.exterior.coords), color, hatch, edge=_INK, zorder=5)
                for ring in piece.interiors:
                    sheet.fill(at + k * onp.asarray(ring.coords), "white", edge=_INK, zorder=6)
        sheet.line(onp.concatenate([drawn, drawn[:1]]), lw=sheet.lw("heavy"))
        room.lines(drawn)

        ### Chord below, thickness at the right
        dims = []
        lo, hi = drawn.min(axis=0), drawn.max(axis=0)
        sheet.dimension([lo[0], drawn[onp.argmin(drawn[:, 0]), 1]], [hi[0], drawn[onp.argmax(drawn[:, 0]), 1]],
                        lo[1] - 8.0, f"{u.text(chord)}", "x")
        dims.append(Dimension(f"{name}: chord at {f:g}", u.value(chord), u.unit,
                              f"Wing '{name}'.section_at({f:g}): u extent", "section"))
        u_top, u_bottom = drawn[onp.argmax(drawn[:, 1])], drawn[onp.argmin(drawn[:, 1])]
        sheet.dimension(u_bottom, u_top, hi[0] + 10.0, f"{u.text(depth)} depth", "y")
        dims.append(Dimension(f"{name}: depth at {f:g}", u.value(depth), u.unit,
                              f"Wing '{name}'.section_at({f:g}): v extent, normal to its chord line", "section"))
        dims.append(Dimension(f"{name}: thickness at {f:g}", u.value(thickness), u.unit,
                              f"Airfoil of Wing '{name}'.section_at({f:g}): max_thickness() x chord", "section"))
        sheet.text((left, lo[1] - 16.0), f"THICKNESS {u.text(thickness)} {u.unit} ({thickness / chord:.1%} OF THE CHORD) AT "
                   f"{x_thickest:.0%} OF THE CHORD, AS Airfoil.max_thickness(); DEPTH: ITS EXTENT NORMAL TO THE CHORD LINE.",
                   size=_TABLE_FONT, va="top")

        ### The key and the layers' table, from the layout
        rows = []
        structure = _structure_of(wing)
        for item in (structure.items if structure is not None else []):
            kind = type(item).__name__
            stock = getattr(item, "stock", None)
            if kind == "ControlSurfaceSplit" and item.spar is not None:  # Its spars at the hinge
                rows.append([f"spars at the hinge of {item.name}", u.text(item.spar.thickness, fine=True), item.spar.name])
                dims.append(Dimension(f"spars at the hinge of {item.name}: thickness", u.value(item.spar.thickness, fine=True),
                                      u.unit, "ControlSurfaceSplit.spar.thickness", "section"))
            elif hasattr(item, "thickness_at"):  # A spar cap
                for side in (("upper", "lower") if item.side == "both" else (item.side,)):
                    h = item.thickness_at(f)
                    names = ", ".join(layer.stock.name for layer in item._present(f))
                    rows.append([f"spar cap at {item.x_over_c:g} c, {side}", f"{u.text(h, fine=True)}", names])
                    dims.append(Dimension(f"spar cap at {item.x_over_c:g} c {side}: stack", u.value(h, fine=True), u.unit,
                                          f"SparCap.thickness_at({f:g})", "section"))
            elif stock is not None and kind != "Ribs":
                size = stock.thickness if stock.thickness is not None else stock.diameter
                extra = f" over {item.chord[0]:g} to {item.chord[1]:g} c, {item.side}" if hasattr(item, "chord") else ""
                label = {"Skin": "skin", "Film": "film", "ShearWeb": "shear web", "LeadingEdge": "leading edge",
                         "TrailingEdge": "trailing edge", "Spar": "spar"}.get(kind, kind) + extra
                rows.append([label, "" if size is None else f"{u.text(size, fine=True)}", stock.name])
                if size is not None:
                    dims.append(Dimension(f"{label}: thickness", u.value(size, fine=True), u.unit,
                                          f"{kind}.stock.thickness", "section"))
        table = _rows(["LAYER", u.unit, "STOCK"], rows)
        y = lo[1] - 22.0
        room.table((left, y), table[1:], title=table[0])
        x_key = left + max([len(r) for r in table] + [40]) * _CHAR * _TABLE_FONT / _FONT_SIZE + 12.0
        kinds = {(group if len(found) == 1 else f"{group}, {family or 'no family'}"): (style.color(group), hatch)
                 for group, found in materials.items() for family, hatch in found.items()}  # Each material of a group
        _key(sheet, room, (x_key, y), "KEY (CUT PARTS; HATCH BY MATERIAL)", kinds)
        del shapely
        sheet.scale_bar((sheet.margin + 4, sheet.margin + 6 + 3 * _LINE), n, 50.0)
        self.dimensions = sheet.dimensions = dims
        return [sheet]


class SparSchedule:
    """
    The spar caps' layer schedule of a wing's structure: each cap's layers (from the skin in), their stock and where
    each ends (its span fraction, and the station's y from the root, from `Wing.section_at()`), and its parts' length,
    as a table; and as a plan strip, each layer a bar along the span, with the ribs' stations. Dimensions are kept as
    data in `dimensions`.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    wing : str | Wing
        The wing, by its name in the package's airplane, or itself.
    paper : str | None
        The paper (default: the package's).
    """

    def __init__(self, wing: "str | Wing", paper: _Paper | None = None):
        self.wing = wing
        self.paper = paper
        self.dimensions: list[Dimension] = []

    def sheets(self, package: DrawingPackage) -> list[Sheet]:
        wing = _wing_of(package.airplane, self.wing)
        name = wing.name or "Wing"
        structure = _structure_of(wing)
        caps = [item for item in (structure.items if structure is not None else []) if hasattr(item, "thickness_at")]
        u = package.style.for_size(abs(float(_station(wing, 1.0)[0][1] - _station(wing, 0.0)[0][1])))  # By its span
        sheet = Sheet(self.paper or package.paper, title=f"SPAR SCHEDULE: {name.upper()}", design_id=package.design_id,
                      style=u)
        left, bottom, right, top = sheet.content
        lengths: dict[str, float] = {}
        for volume in _volumes_of(wing):
            if volume.group == "spar_cap":
                key = volume.name.rsplit(".", 1)[0]
                lengths[key] = lengths.get(key, 0.0) + float(volume._get_shape().length())
        root_y = float(_station(wing, 0.0)[0][1])
        rows, bars, dims = [], [], []
        for c, cap in enumerate(caps):
            for side in (("upper", "lower") if cap.side == "both" else (cap.side,)):
                for k, layer in enumerate(cap.layers):
                    y_end = abs(float(_station(wing, float(layer.ends_at))[0][1]) - root_y)
                    length = lengths.get(f"spar cap {c + 1} {side} layer {k + 1}", 0.0)
                    rows.append([f"{c + 1}", side, k + 1, layer.stock.name, f"{layer.ends_at:.4f}", f"{u.text(y_end)}",
                                 f"{u.text(length)}"])
                    bars.append((f"{c + 1} {side} {k + 1}", y_end, layer.stock))
                    dims.append(Dimension(f"cap {c + 1} {side} layer {k + 1}: ends at", u.value(y_end), u.unit,
                                          f"Wing '{name}'.section_at({layer.ends_at:g}): y from the root", "table"))
                    dims.append(Dimension(f"cap {c + 1} {side} layer {k + 1}: length", u.value(length), u.unit,
                                          "the sum of its parts' Sweep.length()", "table"))
        room = _Room(sheet)
        table = _rows(["CAP", "SIDE", "LAYER", "STOCK", "ENDS AT SPAN FRACTION", "ENDS AT y", "LENGTH"], rows)
        title = table[0] + f"   ({u.unit}; LAYERS FROM THE SKIN IN)"
        y = room.table((left, top), table[1:], title=title)
        # Stack heights at the ribs' stations
        stations = sorted({f for item in structure.items if hasattr(item, "stations") for f in item.stations}) \
            if structure is not None else []
        if caps and stations:
            header = ["STATION y"] + [f"CAP {c + 1} STACK" for c in range(len(caps))]
            stack = [[f"{u.text(abs(float(_station(wing, f)[0][1]) - root_y))}"]
                     + [f"{u.text(cap.thickness_at(f), fine=True)}" for cap in caps] for f in stations]
            lines = _rows(header, stack)
            room.table((left + max(len(r) for r in [*table, title]) * _CHAR * _TABLE_FONT / _FONT_SIZE + 10.0, top),
                       lines[1:], title=lines[0] + f"   ({u.unit}, EACH SIDE)")
            y = min(y, top - (len(lines) + 1) * _LINE * _TABLE_FONT / _FONT_SIZE)
        ### The strip: each layer a bar from the root to its end
        if bars:
            span = abs(float(_station(wing, 1.0)[0][1]) - root_y)
            label_width = max(len(b[0]) for b in bars) * _CHAR * _TABLE_FONT / _FONT_SIZE + 4.0
            x0 = left + label_width
            n = _fit((span * 1000,), (right - x0 - 10.0,))
            k = 1000 / n
            y_bar = y - 14.0
            for i, (label, y_end, stock) in enumerate(bars):  # In the spar caps' color, hatched by their material
                yy = y_bar - i * 4.0
                sheet.fill([[x0, yy - 1.2], [x0 + y_end * k, yy - 1.2], [x0 + y_end * k, yy + 1.2], [x0, yy + 1.2]],
                           u.color("spar_cap"), u.pattern(stock), edge=_INK, lw=sheet.lw("outline"), zorder=10)
                sheet.text((x0 - 2.0, yy), label, size=_TABLE_FONT, ha="right", va="center")
            y_low = y_bar - len(bars) * 4.0
            for f in stations:
                x = x0 + abs(float(_station(wing, f)[0][1]) - root_y) * k
                sheet.line([[x, y_bar + 3.0], [x, y_low + 2.0]], color=_DIM, lw=sheet.lw("thin"), zorder=5)
            sheet.text((x0, y_bar + 4.0), f"SPAN OF ONE HALF AT {_scale_text(n)}; RIB STATIONS GRAY", size=_TABLE_FONT,
                       va="bottom")
            sheet.scale_bar((x0, y_low - 6.0), n, 50.0)
        self.dimensions = sheet.dimensions = dims
        return [sheet]


def _grams(kg: float | None) -> str:
    return "" if kg is None else f"{kg * 1000:.2f}"


class BillOfMaterialsSheet:
    """
    The bill of materials of an airplane (`mfg.bill_of_materials()`) as a table on as many sheets as it takes: each part
    with its group, stock, count, size and masses in g, and the total. Its total is kept in `dimensions`.

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    def __init__(self, airplane: "Airplane | None" = None, paper: _Paper | None = None):
        self.airplane = airplane
        self.paper = paper
        self.dimensions: list[Dimension] = []

    def sheets(self, package: DrawingPackage) -> list[Sheet]:
        from aerosandbox.manufacturing.bill_of_materials import bill_of_materials

        airplane = self.airplane if self.airplane is not None else package.airplane
        if airplane is None:
            raise ValueError("Give `BillOfMaterialsSheet` an airplane, or the package one.")
        bom = bill_of_materials(airplane)

        def unit(key: str, root: bool = False) -> DrawingStyle:  # Each column's, by its own largest value
            values = [float(row[key]) ** (0.5 if root else 1.0) for row in bom if row[key] is not None]
            return package.style.for_size(max(values, default=0.0))

        area, thickness, length = unit("area [m^2]", root=True), unit("thickness [m]"), unit("length [m]")
        squared = {"mm": ("mm²", 1e6, 0), "m": ("m²", 1.0, 6)}[area.unit]  # To 1 mm^2
        rows = []
        for row in bom:
            a, t, s = row["area [m^2]"], row["thickness [m]"], row["length [m]"]
            rows.append([row["name"], row["group"] or "", row["stock"] or "", row["count"],
                         "" if a is None else f"{a * squared[1]:.{squared[2]}f}",
                         "" if t is None else thickness.text(t, fine=True), "" if s is None else length.text(s),
                         _grams(row["unit mass [kg]"]), _grams(row["total mass [kg]"])])
        total = bom.total_mass()
        self.dimensions = [Dimension("total mass", round(total * 1000, 2), "g", "bill_of_materials().total_mass()",
                                     "table")]
        return _paged(package, "BILL OF MATERIALS", ["PART", "GROUP", "STOCK", "COUNT", f"AREA {squared[0]}",
                                                    f"THICKNESS {thickness.unit}", f"LENGTH {length.unit}", "UNIT g",
                                                    "TOTAL g"], rows, self.paper, units="as in the columns, g",
                      footer=[f"TOTAL {total * 1000:.2f} g, {len(bom)} PARTS AS GIVEN (MIRROR TWINS IN THE COUNT)."])


class MassTable:
    """
    The masses of an airplane's parts by group and its center of gravity (`airplane.mass_properties()`), and with a
    sizing model's masses by group (`model`), their comparison by `mfg.compare_mass()`, with its notes (such as a double
    count). Its numbers are kept in `dimensions` (masses in g, the center of gravity in the drawing's unit) and `rows`.
    `tolerance` and `cg_tolerance` are those of `mfg.compare_mass()`.

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    def __init__(self, model: dict | None = None, tolerance: float = 0.05, airplane: "Airplane | None" = None,
                 paper: _Paper | None = None, *, cg_tolerance: float = 0.01):
        self.model = model
        self.tolerance = tolerance
        self.cg_tolerance = cg_tolerance
        self.airplane = airplane
        self.paper = paper
        self.dimensions: list[Dimension] = []
        self.rows: list[dict] = []

    def sheets(self, package: DrawingPackage) -> list[Sheet]:
        from aerosandbox.manufacturing.bill_of_materials import bill_of_materials, compare_mass

        airplane = self.airplane if self.airplane is not None else package.airplane
        if airplane is None:
            raise ValueError("Give `MassTable` an airplane, or the package one.")
        if self.model is not None:
            self.rows = compare_mass(airplane, self.model, self.tolerance, cg_tolerance=self.cg_tolerance)
        else:
            self.rows = [{"group": g, "model mass [kg]": None, "parts mass [kg]": m, "difference": None,
                          "within tolerance": None, "note": ""} for g, m in bill_of_materials(airplane).mass_by_group().items()]
        rows, notes = [], []
        for row in self.rows:
            difference = row["difference"]
            ok = row["within tolerance"]
            rows.append([row["group"] or "(none)", _grams(row["model mass [kg]"]), _grams(row["parts mass [kg]"]),
                         "" if difference is None else f"{difference * 100:+.1f}",
                         "" if ok is None or self.model is None else ("yes" if ok else "NO")])
            self.dimensions.append(Dimension(f"{row['group']}: parts mass", round(row["parts mass [kg]"] * 1000, 2), "g",
                                             f"mass of the parts of the group {row['group']!r}", "table"))
            if row["note"]:
                notes.append(f"{row['group']}: {row['note']}")
        mass = airplane.mass_properties()
        cg = [float(onp.asarray(getattr(mass, f"{a}_cg"))) for a in "xyz"]
        u = package._style_of(airplane)  # The center of gravity: by the airplane
        total = float(onp.asarray(mass.mass))
        self.dimensions.append(Dimension("total mass", round(total * 1000, 2), "g", "airplane.mass_properties().mass",
                                         "table"))
        for a, value in zip("xyz", cg):
            self.dimensions.append(Dimension(f"CG {a}", u.value(value), u.unit,
                                             f"airplane.mass_properties().{a}_cg", "table"))
        footer = [f"TOTAL {total * 1000:.2f} g; CG AT x {u.text(cg[0])}, y {u.text(cg[1])}, z {u.text(cg[2])} {u.unit} "
                  f"(AIRPLANE AXES, airplane.mass_properties())."]
        if self.model is not None:
            footer.append(f"MODEL: THE SIZING MODEL'S MASSES; WITHIN {self.tolerance:.0%} OF THEM (mfg.compare_mass()).")
            if any("CG shift [m]" in row for row in self.rows):
                footer.append(f"LIMITS FOR A GROUP WITH A CENTER OF GRAVITY: IT MAY MOVE THE AIRPLANE'S "
                              f"{self.cg_tolerance:.0%} OF c_ref ALONG x, AND CHANGE ITS INERTIAS BY "
                              f"{self.tolerance:.0%}.")
        footer += [*_wrapped(notes, 150)]
        return _paged(package, "MASSES AND CENTER OF GRAVITY", ["GROUP", "MODEL g", "PARTS g", "DIFFERENCE %",
                                                               "WITHIN TOLERANCE"], rows, self.paper, footer=footer,
                      style=u, units=f"g, {u.unit}")


def _wrapped(lines: Sequence[str], width: int) -> list[str]:
    import textwrap

    return [w for line in lines for w in (textwrap.wrap(line, width, subsequent_indent="    ") or [""])]


def _kind(part: str) -> str:
    """The kind of a finding's part: its name without numbers and " (mirror)", such as "rib tail" for "rib 3 tail"."""
    import re

    sides = part.replace(" (mirror)", "").split(" / ")
    return " / ".join(re.sub(r"\s+", " ", re.sub(r"\b\d+(\.\d+)*\b", "", side)).strip() or side for side in sides)


class Notes:
    """
    The notes of a design: any notes of your own; the `Finding`s of `mfg.check()` in groups, one line each (the check,
    the kind of part, such as "rib tail" for the parts "rib 1 tail", "rib 2 tail (mirror)", ..., how many, and the worst
    amount and where), then each finding in a table under its group (part, amount, what failed); and the checks that
    did not run, on as many sheets as they take. The groups are kept as data in `groups`.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    findings : list[Finding] | None
        The findings; None (the default): those of `mfg.check()` on the package's airplane.
    notes : sequence of str
        More notes, first.
    """

    def __init__(self, findings: Any = None, notes: Sequence[str] = (), paper: _Paper | None = None):
        self.findings = findings
        self.notes = list(notes)
        self.paper = paper
        self.groups: list[dict[str, Any]] = []

    def sheets(self, package: DrawingPackage) -> list[Sheet]:
        findings = self.findings
        if findings is None:
            from aerosandbox.manufacturing.checks import check

            if package.airplane is None:
                raise ValueError("Give `Notes` its findings, or the package an airplane to check.")
            findings = check(package.airplane)
        self.findings = findings
        import textwrap

        grouped: dict[tuple[str, str], list] = {}
        for finding in findings:
            grouped.setdefault((finding.check, _kind(finding.part)), []).append(finding)
        self.groups = []
        for (check, kind), members in grouped.items():
            worst = max(members, key=lambda x: abs(x.amount))
            self.groups.append({"check": check, "kind": kind, "count": len(members), "worst": worst.amount,
                                "unit": worst.unit, "part": worst.part, "findings": members})
        probe = Sheet(self.paper or package.paper, design_id="")
        width = int((probe.content[2] - probe.content[0]) / (_CHAR * _TABLE_FONT / _FONT_SIZE)) - 2
        probe.close()
        lines = [f"{i + 1}. {note}" for i, note in enumerate(self.notes)]
        if self.notes:
            lines.append("")
        if not findings:
            lines.append("mfg.check() FOUND NO PROBLEMS.")
        else:
            lines.append(f"mfg.check() FOUND {len(findings)}, IN {len(self.groups)} GROUPS (DETAILS BELOW):")
            for k, g in enumerate(self.groups):
                lines.append(f"{k + 1}. {g['check'].upper()}, {g['kind']}: {g['count']} "
                             f"{'PART' if g['count'] == 1 else 'PARTS'}; WORST {g['worst']:.3f} {g['unit']}, {g['part']}")
        lines += [f"NOT CHECKED: {why}" for why in getattr(findings, "skipped", [])]
        blocks = [[line] for line in _wrapped(lines, width)]  # Each kept whole on one sheet
        header, start = None, len(blocks)
        if findings:
            name_width = max(len(x.part) for x in findings)
            header = f"{'PART'.ljust(name_width)}  {'AMOUNT':>10}  {'UNIT':<5}  WHAT"
            blocks += [[""], ["DETAILS", header]]
            start = len(blocks)
            indent = name_width + 21
            for k, g in enumerate(self.groups):
                for j, x in enumerate(g["findings"]):
                    head = f"{x.part.ljust(name_width)}  {x.amount:>10.3f}  {x.unit:<5}  "
                    what = textwrap.wrap(x.what, max(width - indent, 20)) or [""]
                    block = [head + what[0], *[" " * indent + w for w in what[1:]]]
                    blocks.append(([f"{k + 1}. {g['check'].upper()}, {g['kind']}:"] if j == 0 else []) + block)
        return _paged_blocks(package, "NOTES", blocks, self.paper, header, start)


def _paged_blocks(package: DrawingPackage, title: str, blocks: list[list[str]], paper: _Paper | None,
                  header: str | None = None, header_from: int = 0) -> list[Sheet]:
    """
    Lines on as many sheets as they take, each block of lines whole on one sheet; each sheet that continues the blocks
    from `header_from` on starts with `header`.
    """
    sheets: list[Sheet] = []
    i = 0
    while i < len(blocks) or not sheets:
        sheet = Sheet(paper or package.paper, title=title, design_id=package.design_id, style=package.style)
        left, bottom, right, top = sheet.content
        n = max(int((top - bottom) / (_LINE * _TABLE_FONT / _FONT_SIZE)) - 2, 1)
        rows = [header] if sheets and header is not None and i >= header_from else []
        while i < len(blocks) and (len(rows) + len(blocks[i]) <= n or not rows):
            rows += blocks[i]
            i += 1
        _Room(sheet).table((left, top), rows, title=title + (" (CONTINUED)" if sheets else ""))
        sheets.append(sheet)
    return sheets


class BoardPlan:
    """
    The building board of a wing at 1:1 (`mfg.jigs.for_structure()`), seen from above, its leading edge up: the comb
    rails as they lie on the board, with their pockets for the ribs' tabs; the cradles, incidence gauges and web
    squares as they stand on it (their footprints, both faces); dashed, the rests and joining jigs, used once the tabs
    are off, each with its station y; and with `wing`, its outline (gray, dashed) and its ribs' stations, with their
    numbers. Tiled across sheets, with registration marks, where the board is larger than the paper. Each rail's outline
    as drawn is kept in `drawn` (as for `PartsAtScale`), its length in `dimensions`.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    jigs : Jigs
        The jigs, from `mfg.jigs.for_structure()` (in the wing's axes, as given).
    wing : str | Wing | None
        The wing, for its ribs' stations: by its name in the package's airplane, or itself.
    paper : str | None
        The paper (default: the package's).
    """

    def __init__(self, jigs: Any, wing: "str | Wing | None" = None, paper: _Paper | None = None):
        self.jigs = jigs
        self.wing = wing
        self.paper = paper
        self.drawn: list[tuple[int, str, onp.ndarray, tuple[float, ...]]] = []
        self.outline = onp.zeros((0, 3))  # The wing's plan outline, in its axes [m], once drawn
        self.dimensions: list[Dimension] = []

    def sheets(self, package: DrawingPackage) -> list[Sheet]:
        from aerosandbox.geometry.parts import Volume, _placed_parts

        jigs = self.jigs
        joining = [*jigs.rests, *jigs.joining]  # Used once the tabs are off: dashed, each with its station
        plates = _placed_parts([*jigs.cradles, *jigs.rails, *[g.volume for g in jigs.gauges], *jigs.web_squares, *joining],
                               Volume)  # fmt: skip
        later = {v.group for v in joining}
        ribs: list = []
        if self.wing is not None:
            wing = _wing_of(package.airplane, self.wing)
            ribs = [v for v in _volumes_of(wing) if v.group == "rib"]
            le, te = (onp.asarray(wing._compute_points(x), dtype=float) for x in (0.0, 1.0))
            self.outline = onp.concatenate([le, te[::-1], le[:1]])
        view = _plan_view(1)
        everything = onp.concatenate([view(face) for v in [*plates, *ribs] for face in _faces(v)] + [view(self.outline)])
        lo, hi = everything.min(axis=0) - 15.0, everything.max(axis=0) + 15.0
        u = package.style.for_size(float((hi - lo).max()) / 1000)  # By the board
        self.dimensions = []
        for rail in jigs.rails:
            outline = onp.asarray(rail._get_shape().outline, dtype=float)
            self.dimensions.append(Dimension(f"{rail.name}: length", u.value(onp.ptp(outline, axis=0).max()), u.unit,
                                             f"the outline of '{rail.name}': its longer extent", "board"))
        rails = [v for v in plates if v.group == "rail"]
        # What is seen from above of the ribs and the jigs on the board (not those used later), each where it is seen:
        # their areas, and their edges (a rail's outline and pockets, a standing jig's faces, a rib's face)
        present = [*ribs, *[v for v in plates if v.group not in later]]
        scene = _part_scene(present, view, u)
        fills = _scene_fills(scene, u) if scene is not None else []
        edges: dict[int, tuple[Any, Any]] = {}
        for b, volume in enumerate(present):
            if volume.group == "rail":
                shape = volume._get_shape()
                rings = [_in_axes(volume, onp.column_stack([r, onp.full(len(r), shape.thickness / 2)]))
                         for r in (shape.outline, *shape.holes)]
                rings = [onp.concatenate([r, r[:1]]) for r in rings]
            else:
                rings = _faces(volume)[:1] if volume.group == "rib" else _faces(volume)
            seen, hidden = scene.lines_on(b, onp.concatenate([_segments(r) for r in rings]))
            if volume.group == "rail":  # A template at 1:1: with hidden lines, dashed where a rib or a jig hides it
                edges[id(volume)] = (seen, list(hidden) if u.hidden_lines else [])
            else:
                edges[id(volume)] = (seen, _dashed(hidden, list(seen)) if u.hidden_lines else [])

        def draw(sheet: Sheet, shift: onp.ndarray, marks: list, window: tuple) -> None:
            moved = _plan_view(1, shift)
            room = _Room(sheet, (-1e9, -1e9, 1e9, 1e9))
            room.boxes += list(marks)
            if len(self.outline):  # The wing's outline at 1:1, gray, dashed: where the edge stock goes
                sheet.line(moved(self.outline), color=_DIM, lw=sheet.lw("thin"), ls=(0, (6, 2)), zorder=3)
                room.lines(moved(self.outline))
            style = sheet.style
            _fill_scene(sheet, fills, 3.5, shift)
            for volume in present:  # Ribs as context, thin and gray; the jigs in outline width
                seen, hidden = edges[id(volume)]
                rib = volume.group == "rib"
                lw, color = (sheet.lw("thin"), _DIM) if rib else (sheet.lw("outline"), _INK)
                _draw_pieces(sheet, seen, lw, 4 if rib else 10, color, shift=shift, window=window)
                _draw_pieces(sheet, hidden, sheet.lw("thin"), 9.9, color, dashed=True, shift=shift, window=window)
            numbers: dict[int, onp.ndarray] = {}
            for volume in ribs:
                number = _rib_number(volume.name)
                if number is not None:
                    numbers.setdefault(number, moved(_faces(volume)[0]))
            for volume in plates:  # Used later: both faces' outlines, dashed, over the rest
                if volume.group in later and _meets(onp.concatenate([moved(f) for f in _faces(volume)]), window):
                    for face in _faces(volume):
                        sheet.line(moved(face), ls=_HIDDEN)
            for volume in plates:
                faces = onp.concatenate([moved(face) for face in _faces(volume)])
                c = faces.mean(axis=0)
                room.points = onp.concatenate([room.points, faces])
                if volume.group != "rail":
                    heights = [faces[:, 1].max() + 3.0, faces[:, 1].min() - 3.0,
                               *[faces[:, 1].max() - d for d in (8.0, 16.0, 24.0, 32.0, 40.0, 48.0)]]
                    label = volume.name
                    if volume.group in later:  # Where it goes once the tabs are off: its plane's station, as a rib's
                        label += f" (to join), y = {style.text(float(volume._xyz[1]))} {style.unit}"
                        heights = [c[1] + d for d in (0.0, 4.0, -4.0, 8.0, -8.0, 12.0, -12.0)] + heights  # Beside it
                    if room.text([[c[0] + 3.0, y] for y in heights], label, size=_TABLE_FONT, ha="left") is None:
                        room.text([[c[0] - 3.0, y] for y in heights], label, size=_TABLE_FONT, ha="right")
            for number, face in numbers.items():
                room.text([[face[:, 0].mean(), face[:, 1].max() + 2.5 + 3.5 * r] for r in range(3)], f"rib {number}",
                          size=_TABLE_FONT, va="bottom")
            for volume in rails:
                ring = moved(_in_axes(volume, onp.column_stack([volume._get_shape().outline,
                                                                 onp.zeros(len(volume._get_shape().outline))])))
                c = ring.mean(axis=0)
                room.text([[c[0], ring[:, 1].min() - 3.0], [c[0], ring[:, 1].max() + 3.0]], volume.name,
                          size=_TABLE_FONT)

        out: list[Sheet] = []
        self.drawn = []
        tiles = _Tiles((lo[0], lo[1], hi[0], hi[1]), "BOARD PLAN AT 1:1", package, self.paper,
                       [view(face) for v in [*plates, *ribs] for face in _faces(v)] + [view(self.outline)], style=u)
        for sheet, windows in tiles.sheets(draw):
            sheet.scale = sheet.title_block.scale = "1:1"
            for shift, window in windows:
                for volume in rails:
                    outline = volume._get_shape().outline
                    ring = _plan_view(1, shift)(_in_axes(volume, onp.column_stack([outline, onp.zeros(len(outline))])))
                    if _shows(ring, window):
                        self.drawn.append((len(out), volume.name, ring, window))
            left, bottom = sheet.content[0], tiles.bottom + 1.0
            sheet.text((left, bottom - 2.0), "BOARD SEEN FROM ABOVE, LEADING EDGE UP; THE OTHER HALF'S IS ITS MIRROR "
                       "IMAGE. RAILS LIE ON THE BOARD; CRADLES, GAUGES AND SQUARES STAND ON IT; DASHED: TO JOIN THE HALVES. "
                       "JOIN TILES AT THE CROSSES.",
                       size=_TABLE_FONT, va="top")
            out.append(sheet)
        return out
