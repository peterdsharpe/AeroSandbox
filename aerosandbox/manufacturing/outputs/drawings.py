"""
Drawing sheets of an airplane: paper sheets with a title block, views at drafting scales, a multi-page PDF package, and
the dimensioned three-view.

Everything on a sheet is drawn in mm on the paper: a sheet's Matplotlib axes span the whole figure, with one data unit
per mm, so that a view at 1:1 prints exactly (100 mm of a part is 100 mm on paper). The look, as Peter approved it
(2026-12-28): dimensions in mm, angles in degrees, third-angle projection, US Letter and Tabloid paper (A4 and A3 as
options), monospaced lettering, black outlines and gray dimensions.

The three-view follows third-angle projection (ASME Y14.3): the front view (the airplane seen from ahead, its right
wing on the sheet's left) is the principal view; the top view (seen from above) is above it, nose down; the right-side
view (seen from the right of the front view, which is the airplane's left side) is to its right, nose left.
"""

from __future__ import annotations

import datetime
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, Sequence

import numpy as onp

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from aerosandbox.geometry.airplane import Airplane
    from aerosandbox.geometry.fuselage import Fuselage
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
SCALES: tuple[float, ...] = (1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000)  # Drafting scales 1:n
_FONT_SIZE = 7.0  # [pt]
_LINE = _FONT_SIZE * 1.35 / 72 * _MM_PER_INCH  # Height of a line of text [mm]
_CHAR = _FONT_SIZE * 0.6 / 72 * _MM_PER_INCH  # Width of a character of a monospaced font [mm]
_INK = "black"
_DIM = "0.45"  # Dimensions, extension lines and other context: gray
_OUTLINE = 0.35 * 72 / _MM_PER_INCH  # Line widths [pt] for widths [mm]
_THIN = 0.18 * 72 / _MM_PER_INCH
_ARROW = (2.5, 0.45)  # Arrowhead length and half-width [mm]
_GAP = 1.0  # Between an outline and its extension line [mm]
_Point = Sequence[float] | onp.ndarray  # A sheet point [mm]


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


def _numbers(value: Any, what: str, ndim: int) -> onp.ndarray:
    """
    `value` as a NumPy array of floats with `ndim` axes; a clear error if it holds optimization variables, tensors, or
    a batch of airplanes. (Local to the drawings until the shared check of the manufacturing lanes lands.)
    """
    if not isinstance(value, (onp.ndarray, float, int, onp.floating, onp.integer)) or (
        isinstance(value, onp.ndarray) and value.dtype.kind not in "fiu"
    ):
        raise TypeError(
            f"Drawings take numbers, but {what} is a {type(value).__name__}. After a solve, draw `sol(airplane)`."
        )
    array = onp.asarray(value, dtype=float)
    if array.ndim != ndim:
        raise TypeError(
            f"Drawings take one airplane, but {what} has the shape {array.shape} (a batch?). Index one airplane of "
            f"the batch."
        )
    return array


@dataclass
class Dimension:
    """
    One dimension of a drawing, as data: what the drawing says, so that tests compare numbers, not pixels.

    `value` is in `unit` ("mm", "deg" or "% MAC"), as written on the sheet (to its rounding); `measures` names the
    geometry it measures; `view` is where it is drawn ("top", "front", "side", or "table" for the data table).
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
            import aerosandbox

            self.software = f"AeroSandbox {aerosandbox.__version__}"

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
    only when that folder is in a git repository.
    """

    def __init__(
        self,
        paper: str = "letter",
        orientation: Literal["landscape", "portrait"] = "landscape",
        margin: float = 10.0,
        title: str = "",
        scale: str = "as noted",
        design_id: str | None = None,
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
        self.title_block = TitleBlock(title=title, scale=scale)
        if design_id is not None:
            self.title_block.design_id = design_id
        self._title_block_artists: list[Artist] = []
        self.rectangle((margin, margin), (self.size[0] - margin, self.size[1] - margin), lw=_OUTLINE)

    @property
    def content(self) -> tuple[float, float, float, float]:
        """The area inside the border and above the title block's band: (left, bottom, right, top) [mm]."""
        m = self.margin + 4.0
        return m, self.margin + self.title_block.size[1] + 6.0, self.size[0] - m, self.size[1] - m

    ##### Drafting primitives, in sheet mm

    def text(self, xy: _Point, s: str, size: float = _FONT_SIZE, **kwargs: Any) -> Artist:
        kwargs = {"ha": "left", "va": "baseline", "color": _INK, "family": self.font, "zorder": 20, **kwargs}
        return self.ax.text(xy[0], xy[1], s, size=size, **kwargs)

    def line(self, points: Any, color: str = _INK, lw: float = _OUTLINE, zorder: float = 10, **kwargs: Any) -> None:
        points = onp.asarray(points, dtype=float)
        self.ax.plot(points[:, 0], points[:, 1], color=color, lw=lw, zorder=zorder, solid_capstyle="round", **kwargs)

    def rectangle(self, a: _Point, b: _Point, lw: float = _THIN, **kwargs: Any) -> None:
        (x0, y0), (x1, y1) = a, b
        self.line([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], lw=lw, **kwargs)

    def _arrowhead(self, tip: onp.ndarray, direction: onp.ndarray) -> None:
        """A filled arrowhead at `tip`, pointing along the unit vector `direction`."""
        import matplotlib.patches as mpatches

        normal = onp.array([-direction[1], direction[0]])
        base = tip - _ARROW[0] * direction
        self.ax.add_patch(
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
            if abs(at - q[1 - k]) > _GAP:
                self.line([start, stop], color=_DIM, lw=_THIN, zorder=14)
        length = ends[1][k] - ends[0][k]
        t = onp.eye(2)[k]
        inside = length > 2 * _ARROW[0] + 1.0
        if inside:
            self.line(ends, color=_DIM, lw=_THIN, zorder=14)
            self._arrowhead(ends[0], -t)
            self._arrowhead(ends[1], t)
        else:
            self.line([ends[0] - (_ARROW[0] + 2) * t, ends[1] + (_ARROW[0] + 2) * t], color=_DIM, lw=_THIN, zorder=14)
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
                  lw=_THIN, zorder=14)
        self.line(points, color=_DIM, lw=_THIN, zorder=14)
        # The label: beside the arc's middle, then further out and up or down, until it is clear
        middle = (theta[0] + theta[-1]) / 2
        outward = onp.array([onp.cos(middle), onp.sin(middle)])
        width = len(label) * _CHAR
        points = onp.concatenate([*(lines or []), points]) if lines else points
        box = (0.0, 0.0, 0.0, 0.0)
        q = vertex
        for step in range(40):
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
            self.ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
                (x + i * length / 5, y), length / 5, 1.5, fc=_INK if i % 2 == 0 else "white", ec=_INK, lw=_THIN,
                zorder=12))
        for i in (0, 5):
            self.text((x + i * length / 5, y + 2.5), f"{i * length / 5 * scale:g}", ha="center", va="bottom")
        self.text((x + length + 3, y), f"mm AT {_scale_text(scale)}", va="bottom")

    def _draw_title_block(self) -> None:
        for artist in self._title_block_artists:
            artist.remove()
        before = set(self.ax.get_children())
        block = self.title_block
        w, h = block.size
        x0, y0 = self.size[0] - self.margin - w, self.margin
        self.rectangle((x0, y0), (x0 + w, y0 + h), lw=_OUTLINE)
        rows = block.rows()
        row_h = h / len(rows)
        for i, (left, right) in enumerate(rows):
            y = y0 + h - (i + 1) * row_h
            if i:
                self.line([[x0, y + row_h], [x0 + w, y + row_h]], lw=_THIN)
            size = 9.0 if i == 0 else _FONT_SIZE
            self.text((x0 + 2, y + 2), left, size=size, weight="bold" if i < 2 else "normal")
            self.text((x0 + w - 2, y + 2), right, size=_FONT_SIZE, ha="right")
        self._third_angle_symbol((x0 - 20, y0 + 6))
        self._title_block_artists = [a for a in self.ax.get_children() if a not in before]

    def _third_angle_symbol(self, xy: _Point) -> None:
        """The symbol of third-angle projection: a truncated cone's side view, its end view to the left."""
        x, y = xy
        self.line([[x + 6, y + 2], [x + 16, y], [x + 16, y + 10], [x + 6, y + 8], [x + 6, y + 2]], lw=_THIN)
        theta = onp.linspace(0, 2 * onp.pi, 61)
        for r in (5.0, 3.0):
            self.line(onp.stack([x + 0.5 + r * onp.cos(theta) - 3, y + 5 + r * onp.sin(theta)], axis=-1), lw=_THIN)
        self.text((x - 8, y - 4), "THIRD ANGLE", size=5.5)

    def save(self, path: str | Path, dpi: float | None = None) -> Path:
        """Save this sheet alone (sheet 1 of 1), as PDF or by the suffix of `path`."""
        self._draw_title_block()
        path = Path(path)
        with _rc():
            self.fig.savefig(path, dpi=dpi)
        return path

    def close(self) -> None:
        import matplotlib.pyplot as plt

        plt.close(self.fig)


def _rc() -> Any:
    """Matplotlib's settings for saving sheets: fonts embedded as TrueType, as print shops and PDF/A prefer."""
    import matplotlib

    return matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42})


class _SheetSource(Protocol):
    """What a drawing package can add: anything that draws its sheets for the package's airplane."""

    def sheets(self, package: "DrawingPackage") -> list[Sheet]: ...


class DrawingPackage:
    """
    A drawing package: sheets in order, saved as one multi-page PDF, each with its title block (sheet n of N).

    `design_id` is every title block's DESIGN field; by default, the git hash of the folder the script runs in, shown
    only when that folder is in a git repository.

    >>> pkg = mfg.DrawingPackage(airplane, name="Feather", paper="tabloid")
    >>> pkg.add(mfg.ThreeView())
    >>> pkg.save("drawings/feather.pdf")
    """

    def __init__(
        self,
        airplane: "Airplane | None" = None,
        name: str | None = None,
        paper: str = "letter",
        design_id: str | None = None,
    ):
        self.airplane = airplane
        self.name = name if name is not None else (getattr(airplane, "name", None) or "Airplane")
        self.paper = paper
        self.design_id = design_id if design_id is not None else _git_hash()
        self.sheets: list[Sheet] = []

    def add(self, item: "Sheet | _SheetSource") -> list[Sheet]:
        """Add a sheet, or the sheets that `item` draws for this package's airplane; returns those added."""
        new = [item] if isinstance(item, Sheet) else item.sheets(self)
        self.sheets.extend(new)
        return new

    def save(self, path: str | Path) -> Path:
        """Write the sheets to one PDF at `path`, numbering them; returns the path."""
        from matplotlib.backends.backend_pdf import PdfPages

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _rc(), PdfPages(path, metadata={"Title": self.name, "Creator": TitleBlock(name=self.name).software}) as pdf:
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
    return [(points, ends), (points * onp.array([1.0, -1.0, 1.0]), ends)]


def _fuselage_skin(fuselage: "Fuselage", n: int = 72) -> onp.ndarray:
    """A fuselage's cross-sections, joined by straight lines: (point, xsec, xyz) [m]."""
    theta = onp.linspace(0, 2 * onp.pi, n + 1)[:-1]
    outlines = [_numbers(o, f"the fuselage '{fuselage.name}'", 2) for o in fuselage._get_outlines(theta)]
    return onp.stack(outlines, axis=1)


def _outline(
    points: onp.ndarray, view: View, ends: tuple[bool, bool] = (True, True)
) -> tuple[list[onp.ndarray], list[onp.ndarray]]:
    """
    The faces and the visible outline of a loft between closed sections, (point, xsec, xyz), in a view: the quads
    and end caps as sheet polygons [mm], and as segments the silhouette, where the projected quads turn over, and the
    end sections (those of `ends`).
    """
    p = view(points)  # (point, xsec, 2)
    a, b = p, onp.roll(p, -1, axis=0)  # Each point and the next around the section
    quads = onp.stack([a[:, :-1], b[:, :-1], b[:, 1:], a[:, 1:]], axis=2)  # (point, section, 4, 2)
    d1, d2 = quads[:, :, 2] - quads[:, :, 0], quads[:, :, 3] - quads[:, :, 1]
    area = 0.5 * (d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0])
    size = onp.ptp(p.reshape(-1, 2), axis=0).max() + 1e-300
    side = onp.sign(onp.where(onp.abs(area) > 1e-9 * size**2, area, 0))
    segments = []
    turns = side != onp.roll(side, 1, axis=0)  # Between quad j-1 and j, along the ruling of point j
    for j, i in zip(*onp.nonzero(turns)):
        segments.append(p[j, i : i + 2])
    if p.shape[1] > 2:
        turns = side[:, 1:] != side[:, :-1]  # Across an inner section
        for j, i in zip(*onp.nonzero(turns)):
            segments.append(onp.stack([a[j, i + 1], b[j, i + 1]]))
    for i, end in zip((0, -1), ends):
        if end:
            segments.append(onp.concatenate([p[:, i], p[:1, i]]))
    faces = list(quads.reshape(-1, 4, 2)) + [p[:, 0], p[:, -1]]
    return faces, segments


def _sampled(polyline: Any, step: float = 0.4) -> onp.ndarray:
    """Points along a polyline (n, 2) [mm], at most `step` apart."""
    polyline = onp.asarray(polyline, dtype=float)
    pieces = [
        a + onp.linspace(0, 1, int(onp.linalg.norm(b - a) / step) + 2)[:, None] * (b - a)
        for a, b in zip(polyline[:-1], polyline[1:])
    ]
    return onp.concatenate(pieces) if pieces else polyline


def _draw_parts(sheet: Sheet, view: View, skins: list[_Skin]) -> list[onp.ndarray]:
    """Draw lofts in a view, the nearer over the farther: white faces, black outlines. Returns the outlines' points."""
    from matplotlib.collections import LineCollection, PolyCollection

    order = sorted(range(len(skins)), key=lambda k: float(onp.mean(skins[k][0] @ view.toward)))
    points: list[onp.ndarray] = []
    for rank, k in enumerate(order):
        faces, segments = _outline(skins[k][0], view, skins[k][1])
        z = 1 + rank * 0.01
        sheet.ax.add_collection(PolyCollection(faces, facecolors="white", edgecolors="white", linewidths=0.3, zorder=z))
        sheet.ax.add_collection(LineCollection(segments, colors=_INK, linewidths=_OUTLINE, zorder=z + 0.005,
                                               capstyle="round", joinstyle="round"))
        points.extend(_sampled(segment) for segment in segments)
    return points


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


def _mac(wing: "Wing") -> tuple[float, onp.ndarray]:
    """The mean aerodynamic chord of a wing [m] and the point of its leading edge on the right half [m]."""
    areas = onp.asarray(wing.area(_sectional=True), dtype=float)
    leading_edges = onp.asarray(wing.aerodynamic_center(chord_fraction=0, _sectional=True), dtype=float)
    return float(wing.mean_aerodynamic_chord()), areas @ leading_edges / onp.sum(areas)


class ThreeView:
    """
    The dimensioned three-view of an airplane in third-angle projection: the front view, the top view above it and the
    right-side view to its right (see this module's notes), at one drafting scale, with a data table, a scale bar and
    the title block.

    The outlines are AeroSandbox's own geometry: the wings' polygon lofts (the airfoils' points, joined straight along
    the span, at zero control deflection) and the fuselages' cross-sections, joined straight. Each view keeps its
    dimensions as data (`View.dimensions`; all of them in `dimensions`), in the units written on the sheet.

    Dimensioned: the span of each wing, its root and tip chords (true lengths, along the chord lines), its mean
    aerodynamic chord and where it is, the dihedral of each of its panels (but a fin's) and the incidence of each
    cross-section; the airplane's length and height; and with `mass_props`, the center of gravity, and with
    `op_point` too, the static margin (from `AeroBuildup`, about the center of gravity, in % of the first wing's MAC).

    `design_id` is the title block's DESIGN field; by default, the git hash of the folder the script runs in, shown
    only when that folder is in a git repository (a `DrawingPackage` sets its own).
    """

    def __init__(
        self,
        airplane: "Airplane | None" = None,
        mass_props: "MassProperties | None" = None,
        op_point: "OperatingPoint | None" = None,
        paper: str | None = None,
        scale: float | None = None,
        design_id: str | None = None,
    ):
        self.airplane = airplane
        self.design_id = design_id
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
        return [self.draw(package.airplane if self.airplane is None else self.airplane, self.paper or package.paper)]

    def draw(self, airplane: "Airplane | None" = None, paper: str | None = None) -> Sheet:
        """Draw the three-view on a new sheet (landscape `paper`, default "letter") and return it."""
        airplane = self.airplane if airplane is None else airplane
        if airplane is None:
            raise ValueError("Give `ThreeView` the airplane to draw.")
        sheet = Sheet(paper or self.paper or "letter", title="THREE-VIEW", design_id=self.design_id)
        sheet.title_block.name = airplane.name or "Airplane"
        wings = list(airplane.wings)
        skins = [skin for wing in wings for skin in _wing_skins(wing)]
        skins += [(_fuselage_skin(fuselage), (True, True)) for fuselage in airplane.fuselages]
        if not skins:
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
        table_width = max(len(r) for r in table) * _CHAR + 4
        table_height = (len(table) + 1) * _LINE

        def fits(n: float) -> bool:
            k = 1000 / n
            width = room_left + extent[1] * k + room_right + gap + max(extent[0] * k + 18, table_width)
            height = room_bottom + extent[2] * k + gap_top + extent[0] * k + room_top
            side_top = bottom + room_bottom + extent[2] * k + 8 + 14 * len(tall) + _LINE
            return width <= right - left and height <= top - bottom and top - side_top >= table_height + 4

        n = self.scale if self.scale is not None else next((n for n in SCALES if fits(n)), SCALES[-1])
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
        self._outlines = {name: _draw_parts(sheet, view, skins) for name, view in self.views.items()}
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
            "DIMENSIONS IN mm, ANGLES IN DEGREES. THIRD-ANGLE PROJECTION.",
            "CHORDS ARE TRUE LENGTHS. OUTLINES AT ZERO CONTROL DEFLECTION.",
            "AIRPLANE AXES: x AFT, y RIGHT, z UP, FROM THE AIRPLANE'S ORIGIN.",
        ]
        sheet.table((sheet.margin + 4, sheet.margin + 4 + 2 * _LINE), notes)
        sheet.scale_bar((sheet.margin + 4, sheet.margin + 6 + 3 * _LINE), n, 100.0 if sheet.size[0] > 300 else 50.0)
        return sheet

    ##### The parts of the drawing

    def _table_rows(self, airplane: "Airplane", wings: list["Wing"]) -> list[str]:
        """The data table's rows (the first is its title); adds the dimensions that only it shows."""
        rows = ["DATA (mm, deg)"]
        self._table = []
        everything = onp.concatenate([s.reshape(-1, 3) for s, _ in self._skins])
        extent = everything.max(axis=0) - everything.min(axis=0)
        self._table.append(Dimension("overall width", round(float(extent[1]) * 1000, 1), "mm",
                                     "y extent of all outlines", "table"))
        rows.append(f"Overall length {extent[0] * 1000:.1f}, width {extent[1] * 1000:.1f}, "
                    f"height {extent[2] * 1000:.1f}")

        def add(name: str, value: float, unit: str, measures: str, text: str) -> None:
            self._table.append(Dimension(name, value, unit, measures, "table"))
            rows.append(text)

        for wing in wings:
            name = wing.name or "Wing"
            mac, le = _mac(wing)
            twists = [float(_numbers(x.twist_deg, f"the twist of '{name}'", 0)) for x in wing.xsecs]
            rows.append(f"{name}:")
            add(f"{name}: MAC", round(mac * 1000, 1), "mm", f"Wing '{name}'.mean_aerodynamic_chord()",
                f"  MAC {mac * 1000:.1f}")
            for axis, value in zip("xyz", le):
                self._table.append(Dimension(f"{name}: MAC leading edge {axis}", round(float(value) * 1000, 1), "mm",
                                             f"Wing '{name}': leading edge of the MAC on the right half", "table"))
            rows.append(f"  MAC LE at x {le[0] * 1000:.1f}, y {le[1] * 1000:.1f}, z {le[2] * 1000:.1f}")
            for i, twist in enumerate(twists):
                self._table.append(Dimension(f"{name}: incidence {i}", round(twist, 2), "deg",
                                             f"Wing '{name}'.xsecs[{i}].twist_deg", "table"))
            rows.append("  incidence " + ", ".join(f"{t:.2f}" for t in twists) + " (xsecs in order)")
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
                rows.append("  dihedral " + ", ".join(f"{d:.2f}" for d in dihedrals))
        if self.mass_props is not None:
            cg = _numbers(onp.array(self.mass_props.xyz_cg, dtype=float), "the center of gravity", 1)
            for axis, value in zip("xyz", cg):
                self._table.append(Dimension(f"CG {axis}", round(value * 1000, 1), "mm",
                                             f"MassProperties.{axis}_cg", "table"))
            rows.append(f"CG at x {cg[0] * 1000:.1f}, y {cg[1] * 1000:.1f}, z {cg[2] * 1000:.1f}")
            margin = self._static_margin(airplane, wings, cg)
            if margin is None:
                rows.append("static margin: give `op_point`")
            else:
                add("static margin", round(margin * 100, 2), "% MAC",
                    f"(x_np - x_cg) / MAC of '{wings[0].name}', AeroBuildup about the CG",
                    f"static margin {margin * 100:.2f}% MAC of {wings[0].name or 'Wing'}")
        return rows

    def _static_margin(self, airplane: "Airplane", wings: list["Wing"], cg: onp.ndarray) -> float | None:
        if self.op_point is None or not wings:
            return None
        from aerosandbox.aerodynamics.aero_3D.aero_buildup import AeroBuildup

        aero = AeroBuildup(airplane=airplane, op_point=self.op_point, xyz_ref=list(cg)).run_with_stability_derivatives(
            alpha=True, beta=False, p=False, q=False, r=False
        )
        return (float(onp.asarray(aero["x_np"])) - float(cg[0])) / float(wings[0].mean_aerodynamic_chord())

    def _dimension(
        self, sheet: Sheet, airplane: "Airplane", flat: list["Wing"], tall: list["Wing"], lo: onp.ndarray,
        hi: onp.ndarray,
    ) -> None:
        front, top, side = self.views["front"], self.views["top"], self.views["side"]
        top.dimensions, front.dimensions, side.dimensions = [], [], []
        mm = lambda meters: round(float(meters) * 1000, 1)  # noqa: E731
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
            sheet.dimension(ends[0], ends[1], at, f"{span * 1000:.1f}", "x")
            top.dimensions.append(Dimension(f"{name}: span", mm(span), "mm",
                                            f"Wing '{name}': y extent of the leading edges", "top"))
            # The tip chord beyond the tip on the +y side (the sheet's left), the root chord beyond the other side's
            side_sign = 1.0 if le[tip, 1] >= 0 else -1.0
            y_far = -y_tip if wing.symmetric else y_other
            for j, which, y_line in [(tip, "tip", side_sign * y_tip), (int(onp.argmin(onp.abs(le[:, 1]))), "root",
                                                                       side_sign * y_far)]:
                chord = float(_numbers(wing.xsecs[j].chord, f"a chord of '{name}'", 0))
                a, b = top(le[j] * onp.array([1, side_sign, 1])), top(te[j] * onp.array([1, side_sign, 1]))
                x_line = top([0, y_line, 0])[0] + (6.0 if which == "root" else -6.0) * side_sign
                sheet.dimension(a, b, x_line, f"{chord * 1000:.1f} {which}", "y")
                top.dimensions.append(Dimension(f"{name}: {which} chord", mm(chord), "mm",
                                                f"Wing '{name}'.xsecs[{j}].chord", "top"))
            # The MAC: drawn at its station, its station dimensioned from the plane of symmetry
            mac, mac_le = _mac(wing)
            mac_le = mac_le * onp.array([1, side_sign, 1])
            ends_mac = top(onp.array([mac_le, mac_le + mac * onp.array([1.0, 0, 0])]))
            sheet.line(ends_mac, color=_INK, lw=_THIN, zorder=16, ls=(0, (8, 2, 1, 2)))
            sheet.text(ends_mac[1] + onp.array([0, 1.5]), f"MAC {mac * 1000:.1f}", ha="center", va="bottom", size=6)
            # Just ahead of the wing, but for the front wing, below the whole view (ahead of the nose)
            front_wing = all(le[:, 0].min() <= w._compute_points(0.0)[:, 0].min() for w in flat)
            base = top([lo[0], 0, 0])[1] - 7.0 if front_wing else top([le[:, 0].min(), 0, 0])[1] - 6.0
            y_root = 0.0 if wing.symmetric else float(le[int(onp.argmin(onp.abs(le[:, 1]))), 1])
            sheet.dimension(top([mac_le[0], y_root, 0]), top([mac_le[0], mac_le[1], 0]), base,
                            f"{abs(mac_le[1] - y_root) * 1000:.1f} {name} MAC", "x")
            top.dimensions.append(Dimension(f"{name}: MAC station", mm(abs(mac_le[1] - y_root)), "mm",
                                            f"Wing '{name}': y of the MAC from its root", "top"))

        ### Front view: dihedral of each panel, at its inboard leading edge, on the right wing (the sheet's left)
        taken = list(self._captions)
        lines = list(self._outlines["front"])
        for wing in flat:
            name = wing.name or "Wing"
            le = wing._compute_points(0.0)
            if wing.symmetric:
                le = le * onp.array([1, onp.sign(le[-1, 1] - le[0, 1]) or 1.0, 1])
            for i in range(len(le) - 1):
                p, q = le[i], le[i + 1]
                d = float(onp.degrees(onp.arctan2(q[2] - p[2], abs(q[1] - p[1]))))
                if not _drawn(d):
                    continue
                vertex = front(p)
                direction = front(q) - vertex
                to = float(onp.degrees(onp.arctan2(direction[1], direction[0])))
                start = 180.0 if direction[0] < 0 else 0.0
                radius = min(18.0, 0.6 * float(onp.linalg.norm(direction)))
                sheet.angle(vertex, radius, start, to, f"{d:.2f}°", taken, lines)
                front.dimensions.append(Dimension(f"{name}: dihedral {i}", round(d, 2), "deg",
                                                  f"Wing '{name}': xsecs {i} to {i + 1}, leading edges", "front"))

        ### Side view: length below, height right, the fins' chords above
        a, b = side([lo[0], 0, lo[2]]), side([hi[0], 0, lo[2]])
        sheet.dimension(a, b, side([0, 0, lo[2]])[1] - 9.0, f"{(hi[0] - lo[0]) * 1000:.1f}", "x")
        side.dimensions.append(Dimension("length", mm(hi[0] - lo[0]), "mm", "x extent of all outlines", "side"))
        a, b = side([hi[0], 0, lo[2]]), side([hi[0], 0, hi[2]])
        sheet.dimension(a, b, b[0] + 9.0, f"{(hi[2] - lo[2]) * 1000:.1f}", "y")
        side.dimensions.append(Dimension("height", mm(hi[2] - lo[2]), "mm", "z extent of all outlines", "side"))
        for i, wing in enumerate(tall):
            name = wing.name or "Wing"
            le, te = wing._compute_points(0.0), wing._compute_points(1.0)
            z_top = side(hi)[1]
            root, tip = int(onp.argmin(le[:, 2])), int(onp.argmax(le[:, 2]))
            height = float(le[tip, 2] - le[root, 2])
            x_line = side([le[:, 0].min(), 0, 0])[0] - 6.0
            sheet.dimension(side(le[root]), side(le[tip]), x_line, f"{height * 1000:.1f} span", "y")
            side.dimensions.append(Dimension(f"{name}: span", mm(height), "mm",
                                             f"Wing '{name}': z extent of the leading edges", "side"))
            for j, which, extra in [(int(onp.argmax(le[:, 2])), "tip", 0.0), (int(onp.argmin(le[:, 2])), "root", 7.0)]:
                chord = float(_numbers(wing.xsecs[j].chord, f"a chord of '{name}'", 0))
                sheet.dimension(side(le[j]), side(te[j]), z_top + 6.0 + extra + 14.0 * i,
                                f"{chord * 1000:.1f} {which}", "x")
                side.dimensions.append(Dimension(f"{name}: {which} chord", mm(chord), "mm",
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
                sheet.ax.add_patch(mpatches.Wedge(tuple(xy), 2.0, 90 * i, 90 * (i + 1), fc=_INK if i % 2 else "white",
                                                  ec=_INK, lw=_THIN, zorder=18))
            sheet.text(xy + onp.array([2.8, -2.0]), "CG", size=6, va="top", zorder=18)
