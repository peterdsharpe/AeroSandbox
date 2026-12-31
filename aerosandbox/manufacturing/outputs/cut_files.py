"""
Cut files of an airplane's flat parts: the parts of one stock nested on sheets of it as sold, each part's grain along
the sheet's, and written as SVG or DXF in mm, cut and score lines and text apart, with a 50 mm calibration square beside
each sheet, since programs that import them differ in their DPI. They are machine files: in mm whatever the units of
the drawings (`mfg.DrawingStyle`), as cutters and their software take them, and with no fills or patterns.

Experimental: its names, arguments and results may change in any 5.x release.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

import numpy as onp

from aerosandbox._optional_packages import optional_package

if TYPE_CHECKING:
    from aerosandbox.geometry.part_shapes import Extrusion
    from aerosandbox.geometry.parts import Volume
    from aerosandbox.manufacturing.materials import Stock

_GRAIN_DEG = {"length": 0.0, "width": 90.0}
"""The direction of a sheet's grain [degrees] from its length, by `Stock.grain`."""
_TOLERANCE = 1e-12  # [m] Of the gap and the sheet's edges, for rounding: a part may sit a gap off another's bounds
_SLIDE = 1e-9  # [m] How near a part slides to the place where it would touch another, by bisection
_CELLS = 1e5  # Of the raster of a sheet, on which a part finds its first free place
_BATCH = 256  # Places of a part checked exactly at once
_TEXT_HEIGHT = 2.5  # [mm] Of the labels
_CALIBRATION = 50.0  # [mm] The side of the calibration square
_MARGIN = 10.0  # [mm] Between a sheet, its title and its calibration square, and between sheets


def _apply(transform: onp.ndarray, points: "onp.ndarray | Sequence") -> onp.ndarray:
    """Points (n, 2) moved by a 3 x 3 transform of the plane."""
    return onp.asarray(points, dtype=float) @ transform[:2, :2].T + transform[:2, 2]


def _turn(angle_deg: float) -> onp.ndarray:
    a = onp.radians(angle_deg)
    return onp.array([[onp.cos(a), -onp.sin(a), 0.0], [onp.sin(a), onp.cos(a), 0.0], [0.0, 0.0, 1.0]])


def _moved(x: float, y: float) -> onp.ndarray:
    return onp.array([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]])


class NestedPart:
    """
    A flat part placed on a sheet: its name, the flat part that is cut (an `asb.Extrusion`: the part's own shape, or a
    `FormedSheet`'s flat pattern), and its transform, the 3 x 3 matrix that takes the part's own (u, v) [m] to the
    sheet's (x, y) [m], x along the sheet's length from its corner. A mirror twin's transform mirrors (its determinant
    is -1), so that its marks and label come out on its top face as on the other half's part.

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    def __init__(self, name: str, shape: "Extrusion", transform: "onp.ndarray | Sequence"):
        self.name = name
        self.shape = shape
        self.transform = onp.asarray(transform, dtype=float)

    def __repr__(self) -> str:
        return f"NestedPart '{self.name}'"

    @property
    def mirrored(self) -> bool:
        """Whether it is cut as the mirror image of its shape: a mirror twin."""
        return bool(onp.linalg.det(self.transform[:2, :2]) < 0)

    @property
    def outline(self) -> onp.ndarray:
        """Its outline on the sheet (n, 2) [m], running the same way round as its shape's (a mirror twin's too)."""
        ring = _apply(self.transform, self.shape.outline)
        return ring[::-1] if self.mirrored else ring

    @property
    def holes(self) -> list[onp.ndarray]:
        """Its holes on the sheet, each (n, 2) [m]."""
        return [_apply(self.transform, hole) for hole in self.shape.holes]

    @property
    def marks(self) -> list[onp.ndarray]:
        """Its marks (score lines) on the sheet, each (n, 2) [m]."""
        return [_apply(self.transform, mark) for mark in self.shape.marks]

    @property
    def grain(self) -> onp.ndarray:
        """The direction of its grain on the sheet."""
        return self.transform[:2, :2] @ onp.asarray(self.shape.grain, dtype=float)

    def _polygon(self):
        import shapely

        return shapely.Polygon(self.outline, self.holes)


class StockSheet:
    """
    One sheet of a stock as sold (`stock.sold_as`: its length, along x, and its width), with the parts nested on it; or
    one length of a stock sold in lengths (a strip, rod or tube: `sold_as` its length, and its width or diameter).

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    def __init__(self, stock: "Stock", parts: list[NestedPart]):
        self.stock = stock
        self.parts = parts

    def __repr__(self) -> str:
        return f"StockSheet of '{self.stock.name}' ({len(self.parts)} parts, {self.fraction_used():.0%} used)"

    @property
    def size(self) -> tuple[float, float]:
        """Its length and width [m]."""
        return _sheet_size(self.stock)

    def fraction_used(self) -> float:
        """The fraction of its area that its parts take, as cut (holes taken out)."""
        length, width = self.size
        return sum(part.shape.area() for part in self.parts) / (length * width)


def _lengths(stock: "Stock") -> tuple[float, float] | None:
    """(The length, the width or diameter) [m] of a stock sold in lengths (a strip, rod or tube: `sold_as` is its
    length); None for another stock."""
    across = stock.width if stock.width is not None else stock.diameter
    if isinstance(stock.sold_as, (int, float)) and across is not None:
        return float(stock.sold_as), float(across)
    return None


def _stock_length(shape) -> float:
    """How long a piece of its stock a `Sweep` is cut from [m]: its path, and as far as its cut ends reach past its
    ends' points."""
    pieces = shape._pieces()
    return shape.length() + shape._reach(pieces[0][3][0]) + shape._reach(pieces[-1][3][1])


def _sheet_size(stock: "Stock") -> tuple[float, float]:
    size = stock.sold_as
    lengths = _lengths(stock)
    if lengths is not None:
        return lengths
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError(
            f"Cut files need a stock sold in sheets, whose `sold_as` is (length, width), or in lengths of a width or "
            f"diameter, whose `sold_as` is the length, but '{stock.name}' is sold as {size!r}."
        )
    return float(size[0]), float(size[1])


def _flat_parts(volumes: list["Volume"], stock: "Stock") -> list[tuple[str, "Extrusion", onp.ndarray]]:
    """Each flat part of the stock: its unique name, the `Extrusion` to cut, and the mirror of a mirror twin."""
    from aerosandbox.geometry.part_shapes import Extrusion, FormedSheet
    from aerosandbox.manufacturing.outputs.cad import _names

    out = []
    for volume, name in zip(volumes, _names(volumes)):
        if volume.stock is not stock and (volume.stock is None or volume.stock != stock):
            continue
        shape = volume._get_shape()
        if isinstance(shape, FormedSheet):
            shape = shape.flat
        if not isinstance(shape, Extrusion):
            continue
        axes = volume._axes
        mirrored = axes is not None and onp.linalg.det(onp.asarray(axes, dtype=float)) < 0
        out.append((name, shape, onp.diag([1.0, -1.0, 1.0]) if mirrored else onp.eye(3)))
    return out


def nest(
    volumes: Iterable["Volume"], stock: "Stock", gap: float = 0.5e-3, margin: float | None = None
) -> list[StockSheet]:
    """
    Nest the flat parts of one stock on sheets of it as sold, by a greedy bottom-left fill: each part, the largest
    first, goes on the first sheet where it fits, else on a new one, as near the sheet's start (x, along its length) as
    it goes, then as near its side (y).

    The flat parts are the volumes of `stock` whose shape is an `asb.Extrusion`, or an `asb.FormedSheet`, whose flat
    pattern is cut; other shapes are left out. A mirror twin is a part of its own, cut as the mirror image. A stock with
    a grain (`stock.grain`, "length" or "width") turns each part so that its grain runs along the sheet's, by 0 or 180
    degrees; one without turns them by 0, 90, 180 or 270 degrees. A part larger than the sheet in every turn raises a
    ValueError that gives its name and size: split it, turn its grain, or use a larger stock.

    A stock sold in lengths (a strip, rod or tube, whose `sold_as` is its length) takes its `asb.Sweep` parts end to
    end along its lengths, `gap` apart (the saw's kerf), by first-fit decreasing: each part as a rectangle as long as
    the stock it is cut from (its path, and its cut ends' reach) and as wide as the stock. A part longer than a length
    raises a ValueError. So `len(nest(...))` is the number of sheets or lengths to buy.

    Each sheet's free places are found on a raster of about `_CELLS` cells and checked exactly; from the first clear
    one, the part slides toward the sheet's side, then toward its start, as far as it stays `gap` from the others
    (exactly, to 1e-9 m). The result depends only on the parts and the stock.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    volumes : Iterable[Volume]
        The parts, placed: `airplane.volumes`, of an airplane of numbers (after a solve, `sol(airplane)`).
    stock : Stock
        The stock to nest, sold in sheets: `stock.sold_as` is (length, width) [m].
    gap : float
        The least distance between two parts [m], for the kerf.
    margin : float | None
        The least distance from a part to the sheet's edges [m], which are rough on a sheet as sold, and where a cutter
        can't cut. None (the default): the gap.

    Returns
    -------
    list[StockSheet]
        The sheets, each with its parts.
    """
    from aerosandbox.geometry._common import numbers_only

    what = "`mfg.nest()`"
    volumes = list(volumes)
    numbers_only(volumes, what)
    for volume in volumes:
        batch = onp.shape(volume._xyz)[:-1] if volume._xyz is not None else ()
        if batch:
            numbers_only(None, what, batch)
    margin = gap if margin is None else margin
    if not (gap >= 0 and margin >= 0):
        raise ValueError(f"The gap and the margin must be zero or more, not {gap} and {margin}.")
    if _lengths(stock) is not None:
        return _nest_lengths(volumes, stock, gap)
    length, width = _sheet_size(stock)
    if stock.grain is not None and stock.grain not in _GRAIN_DEG:
        raise ValueError(f"A sheet's grain runs along its {' or '.join(_GRAIN_DEG)}, not {stock.grain!r}.")
    with optional_package("cad"):
        import shapely

    items = []
    usable = onp.array([length, width]) - 2 * margin
    for name, shape, mirror in _flat_parts(volumes, stock):
        if stock.grain is None:
            turns = [_turn(angle) @ mirror for angle in (0.0, 90.0, 180.0, 270.0)]
        else:
            g = mirror[:2, :2] @ onp.asarray(shape.grain, dtype=float)
            angle = _GRAIN_DEG[stock.grain] - onp.degrees(onp.arctan2(g[1], g[0]))
            turns = [_turn(angle) @ mirror, _turn(angle + 180.0) @ mirror]
        options = []
        for turn in turns:  # Each turned and moved so that its bounds start at the margins
            ring = _apply(turn, shape.outline)
            lo, hi = ring.min(axis=0), ring.max(axis=0)
            placed = _moved(*(margin - lo)) @ turn
            polygon = shapely.Polygon(_apply(placed, shape.outline), [_apply(placed, h) for h in shape.holes])
            options.append((placed, hi - lo, polygon))
        fitting = [o for o in options if onp.all(o[1] <= usable + _TOLERANCE)]
        if not fitting:
            along, across = options[0][1] * 1e3
            turned = "with its grain along the sheet's" if stock.grain is not None else "in each turn of 90 degrees"
            raise ValueError(
                f"The part '{name}' is {along:.1f} x {across:.1f} mm (along the sheet's length x across it), larger "
                f"than a sheet of '{stock.name}', {length * 1e3:.1f} x {width * 1e3:.1f} mm less margins of "
                f"{margin * 1e3:g} mm, {turned}. Split it, turn its grain, or use a larger stock."
            )
        items.append((name, shape, fitting))
    items.sort(key=lambda item: -max(o[1][0] * o[1][1] for o in item[2]))

    sheets: list[_Sheet] = []
    for name, shape, fitting in items:
        candidates = [*sheets, _Sheet(length, width, gap, margin)]  # The open sheets, then a new one, which it fits
        sheet, found = next((s, f) for s in candidates if (f := s.position(fitting)) is not None)
        if sheet not in sheets:
            sheets.append(sheet)
        sheet.add(NestedPart(name, shape, found[0]), found[1])
    return [StockSheet(stock, sheet.parts) for sheet in sheets]


def _nest_lengths(volumes: list["Volume"], stock: "Stock", gap: float) -> list[StockSheet]:
    """`nest()` of a stock sold in lengths: its `Sweep` parts end to end, the longest first, each on the first length
    where it fits."""
    from aerosandbox.geometry.part_shapes import Extrusion, Sweep
    from aerosandbox.manufacturing.outputs.cad import _names

    length, width = _sheet_size(stock)
    pieces = []
    for volume, name in zip(volumes, _names(volumes)):
        shape = volume._get_shape()
        if (volume.stock is stock or (volume.stock is not None and volume.stock == stock)) and isinstance(shape, Sweep):
            needed = _stock_length(shape)
            if needed > length + _TOLERANCE:
                raise ValueError(
                    f"The part '{name}' takes {needed * 1e3:.1f} mm of '{stock.name}', longer than a length of it as "
                    f"sold, {length * 1e3:.1f} mm. Join it from pieces, or use a longer stock."
                )
            pieces.append((name, needed))
    ends: list[float] = []  # Where the last part of each length ends [m]
    parts: list[list[NestedPart]] = []
    thickness = width if stock.thickness is None else float(stock.thickness)  # A rod's: its diameter
    for name, needed in sorted(pieces, key=lambda p: -p[1]):
        k = next((k for k, end in enumerate(ends) if end + gap + needed <= length + _TOLERANCE), None)
        if k is None:  # A new length
            k = len(ends)
            ends.append(-gap)
            parts.append([])
        rectangle = Extrusion([[0, -width / 2], [needed, -width / 2], [needed, width / 2], [0, width / 2]], thickness)
        parts[k].append(NestedPart(name, rectangle, _moved(ends[k] + gap, width / 2)))
        ends[k] += gap + needed
    return [StockSheet(stock, p) for p in parts]


class _Sheet:
    """
    A sheet being filled: its parts, their polygons [m], and a raster of the cells inside its margins whose centers lie
    within the gap of a part, which shows where a new part may fit, to be checked exactly.
    """

    def __init__(self, length: float, width: float, gap: float, margin: float):
        self.length, self.width, self.gap, self.margin = length, width, gap, margin
        self.cell = float(onp.sqrt(max(length - 2 * margin, 0) * max(width - 2 * margin, 0) / _CELLS)) or 1.0
        shape = onp.maximum(onp.ceil((onp.array([length, width]) - 2 * margin) / self.cell).astype(int), 1)
        self.taken = onp.zeros(shape, dtype=bool)  # [along x, along y]
        self.parts: list[NestedPart] = []
        self.polygons: list = []

    def _centers(self, lo, hi) -> tuple:
        """The cells' indices from `lo` to `hi` (inclusive) along x and y, and their centers [m]."""
        a, b = (onp.arange(lo[k], hi[k] + 1) for k in (0, 1))
        x, y = onp.meshgrid(self.margin + (a + 0.5) * self.cell, self.margin + (b + 0.5) * self.cell, indexing="ij")
        return a, b, x, y

    def add(self, part: NestedPart, polygon) -> None:
        import shapely

        self.parts.append(part)
        self.polygons.append(polygon)
        x0, y0, x1, y1 = onp.array(polygon.bounds) + [-self.gap, -self.gap, self.gap, self.gap]
        lo = onp.maximum(onp.floor((onp.array([x0, y0]) - self.margin) / self.cell).astype(int), 0)
        hi = onp.minimum(onp.floor((onp.array([x1, y1]) - self.margin) / self.cell).astype(int), onp.array(self.taken.shape) - 1)
        if onp.all(hi >= lo):
            a, b, x, y = self._centers(lo, hi)
            self.taken[onp.ix_(a, b)] |= shapely.dwithin(polygon, shapely.points(x, y), self.gap)

    def position(self, options: list) -> tuple | None:
        """
        The bottom-left place of a part in its best turn: (its transform, its polygon there), or None. For each turn,
        the places on the raster where its cells meet no taken cell, the least x first, then the least y, are checked
        exactly, a batch at a time; the first that is clear slides down, then left, as far as it stays clear. Of the
        turns, the one that ends at the least x, then y.
        """
        import shapely
        from scipy.signal import fftconvolve

        tree = shapely.STRtree(self.polygons)
        gap, cell, taken = self.gap, self.cell, self.taken
        used = sum(p.area for p in self.polygons)

        best = None
        for placed, size, polygon in options:
            if used + polygon.area > self.length * self.width:
                continue
            count = shapely.get_num_coordinates(polygon)

            def blocked(offsets: onp.ndarray) -> onp.ndarray:
                """Whether the part, moved by each offset (m, 2), comes nearer to another part than the gap."""
                moved = shapely.transform(onp.full(len(offsets), polygon), lambda p: p + onp.repeat(offsets, count, axis=0))
                near, other = tree.query(moved, predicate="dwithin", distance=gap)
                close = shapely.distance(moved[near], tree.geometries[other]) < gap - _TOLERANCE
                out = onp.zeros(len(offsets), dtype=bool)
                out[near[close]] = True
                return out

            def clear(at) -> bool:
                return not blocked(onp.asarray(at, dtype=float)[None])[0]

            # Offsets of the part, in cells, from the margins, as far as it stays inside them
            room = onp.floor((onp.array([self.length, self.width]) - 2 * self.margin - size) / cell + 1e-9).astype(int)
            room = onp.minimum(room, onp.array(taken.shape) - 1)
            if self.polygons:
                cells = onp.ceil(size / cell - 1e-9).astype(int)
                _, _, x, y = self._centers((0, 0), cells - 1)
                mask = shapely.contains_xy(polygon, x, y).astype(float)
                padded = onp.zeros(onp.array(taken.shape) + cells, dtype=float)
                padded[: taken.shape[0], : taken.shape[1]] = taken
                hits = fftconvolve(padded, mask[::-1, ::-1], mode="valid")[: room[0] + 1, : room[1] + 1]
                free = onp.argwhere(hits < 0.5)
                free = free[onp.lexsort((free[:, 1], free[:, 0]))] * cell
            else:
                free = onp.zeros((1, 2))
            if best is not None:  # Only where it could end before the best turn so far
                free = free[free[:, 0] <= best[0][0] + _TOLERANCE]
            start = None
            for k in range(0, len(free), _BATCH):
                batch = free[k : k + _BATCH]
                fits = onp.flatnonzero(~blocked(batch))
                if len(fits):
                    start = batch[fits[0]]
                    break
            if start is None:
                continue
            at = onp.asarray(start, dtype=float)
            for axis in (1, 0):  # Down, then left: straight to the margin if clear there, else by bisection
                edge = at.copy()
                edge[axis] = 0.0
                if clear(edge):
                    at = edge
                    continue
                low = 0.0
                while at[axis] - low > _SLIDE:
                    middle = at.copy()
                    middle[axis] = (at[axis] + low) / 2
                    if clear(middle):
                        at = middle
                    else:
                        low = middle[axis]
            if best is None or tuple(at) < tuple(best[0]):
                best = (at, placed, polygon)
        if best is None:
            return None
        at, placed, polygon = best
        return _moved(*at) @ placed, shapely.transform(polygon, lambda p: p + at)


##### Writers


class _Drawing:
    """
    What a cut file draws, in mm, the sheets one above another, the first at the top, each with its parts, its outline and a
    title above it, and below it the calibration square, labeled.
    """

    def __init__(self, sheets: "StockSheet | Sequence[StockSheet]"):
        sheets = [sheets] if isinstance(sheets, StockSheet) else list(sheets)
        if not sheets:
            raise ValueError("A cut file needs at least one sheet; `mfg.nest()` found no parts of that stock.")
        self.sheets = sheets
        self.parts: list[tuple[str, list[onp.ndarray]]] = []  # Each part's name, and its outline and holes
        self.score: list[onp.ndarray] = []
        self.lines: list[onp.ndarray] = []  # The sheets' outlines
        self.squares: list[onp.ndarray] = []  # The calibration squares
        self.labels: list[tuple[str, float, float]] = []  # Each text and its middle
        bottoms: list[float] = []
        top = 0.0  # Each sheet's lower edge, from the last sheet up
        for sheet in sheets[::-1]:
            bottoms.insert(0, top + _MARGIN + _CALIBRATION + _MARGIN)
            top = bottoms[0] + 1e3 * sheet.size[1] + _MARGIN
        right = 0.0
        for k, (sheet, y0) in enumerate(zip(sheets, bottoms)):
            length, width = (1e3 * s for s in sheet.size)
            corner = onp.array([0.0, y0 - _MARGIN - _CALIBRATION])
            self.squares.append(onp.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * _CALIBRATION + corner)
            self.labels.append((f"{_CALIBRATION:g} x {_CALIBRATION:g} mm", *(corner + _CALIBRATION / 2)))
            self.lines.append(onp.array([[0, 0], [length, 0], [length, width], [0, width]]) + [0, y0])
            for part in sheet.parts:
                self.parts.append((part.name, [1e3 * ring + [0, y0] for ring in [part.outline, *part.holes]]))
                self.score += [1e3 * mark + [0, y0] for mark in part.marks]
                inside = part._polygon().point_on_surface()
                self.labels.append((part.name, 1e3 * inside.x, 1e3 * inside.y + y0))
            grain = "" if sheet.stock.grain is None else f", grain along its {sheet.stock.grain}"
            title = (
                f"{sheet.stock.name}: sheet {k + 1} of {len(sheets)}, {length:g} x {width:g} mm{grain}, "
                f"{len(sheet.parts)} parts, {sheet.fraction_used():.0%} used"
            )
            self.labels.append((title, length / 2, y0 + width + _MARGIN / 2))
            right = max(right, length)
        self.lower_left = (-_MARGIN, 0.0)
        self.upper_right = (right + _MARGIN, top)


def _xml(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _number(x: float) -> str:
    """A length in mm, to 1e-9 mm."""
    text = f"{x:.9f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def write_svg(sheets: "StockSheet | Sequence[StockSheet]", path: str | Path) -> Path:
    """
    Write nested sheets (`mfg.nest()`) as one SVG file in mm (its `width` and `height` in mm, one unit of its `viewBox`
    a mm), the sheets one above another: the cut lines red (group "cut": each part one path, its outline and holes,
    titled with its name), the score lines blue ("score"), and in black ("text") each part's name on it, each sheet's
    outline and title, and below each sheet a 50 mm calibration square, labeled: measure it after importing, since
    programs differ in their DPI. The first sheet is at the top. The text is SVG text: some cutting programs leave it
    out. The sheets' outlines and the squares are lines of the "text" group: set it to draw, or off, not to cut.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    sheets : StockSheet | Sequence[StockSheet]
        The sheets.
    path : str | Path
        The SVG file.

    Returns
    -------
    Path
        The file written.
    """
    drawing = _Drawing(sheets)
    (left, bottom), (right, top) = drawing.lower_left, drawing.upper_right

    def d(rings, closed: bool) -> str:  # SVG's y runs down
        return " ".join(
            "M " + " L ".join(f"{_number(x)} {_number(top - y)}" for x, y in ring) + (" Z" if closed else "")
            for ring in rings
        )

    w, h = right - left, top - bottom
    name = drawing.sheets[0].stock.name if drawing.sheets else ""
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_number(w)}mm" height="{_number(h)}mm" '
        f'viewBox="{_number(left)} 0 {_number(w)} {_number(h)}">',
        f"<title>{_xml(name)}: {len(drawing.sheets)} sheets, {len(drawing.parts)} parts, mm</title>",
        '<g id="cut" fill="none" stroke="#ff0000" stroke-width="0.1">',
        *[f'<path d="{d(rings, True)}"><title>{_xml(part)}</title></path>' for part, rings in drawing.parts],
        "</g>",
        '<g id="score" fill="none" stroke="#0000ff" stroke-width="0.1">',
        *[f'<path d="{d([mark], False)}"/>' for mark in drawing.score],
        "</g>",
        '<g id="text" fill="none" stroke="#000000" stroke-width="0.1">',
        *[f'<path d="{d([line], True)}"/>' for line in drawing.lines],
        *[f'<path id="calibration_{k + 1}" d="{d([square], True)}"/>' for k, square in enumerate(drawing.squares)],
        *[
            f'<text x="{_number(x)}" y="{_number(top - y)}" font-size="{_TEXT_HEIGHT:g}" fill="#000000" stroke="none" '
            f'text-anchor="middle" dominant-baseline="middle">{_xml(text)}</text>'
            for text, x, y in drawing.labels
        ],
        "</g>",
        "</svg>",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")
    return path


def write_dxf(sheets: "StockSheet | Sequence[StockSheet]", path: str | Path) -> Path:
    """
    Write nested sheets (`mfg.nest()`) as one DXF file (R2010) in mm, the sheets one above another, on the layers CUT
    (each part's outline, then its holes, as closed polylines), SCORE (its marks) and TEXT (each part's name on it, each
    sheet's outline and title, and below each sheet a 50 mm calibration square, labeled: measure it after importing).
    The first sheet is at the top. The sheets' outlines and the squares are on the layer TEXT: set it to draw, or off,
    not to cut.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    sheets : StockSheet | Sequence[StockSheet]
        The sheets.
    path : str | Path
        The DXF file.

    Returns
    -------
    Path
        The file written.
    """
    with optional_package("cad"):
        import ezdxf
        from ezdxf import units
        from ezdxf.enums import TextEntityAlignment

    drawing = _Drawing(sheets)
    document = ezdxf.new("R2010")
    document.units = units.MM
    document.header["$MEASUREMENT"] = 1  # Metric
    for name, color in (("CUT", 1), ("SCORE", 5), ("TEXT", 7)):  # Red, blue, black or white
        document.layers.add(name, color=color)
    space = document.modelspace()
    for _, rings in drawing.parts:
        for ring in rings:
            space.add_lwpolyline(ring.tolist(), close=True, dxfattribs={"layer": "CUT"})
    for mark in drawing.score:
        space.add_lwpolyline(mark.tolist(), dxfattribs={"layer": "SCORE"})
    for line in [*drawing.lines, *drawing.squares]:
        space.add_lwpolyline(line.tolist(), close=True, dxfattribs={"layer": "TEXT"})
    for text, x, y in drawing.labels:
        entity = space.add_text(text, height=_TEXT_HEIGHT, dxfattribs={"layer": "TEXT"})
        entity.set_placement((x, y), align=TextEntityAlignment.MIDDLE_CENTER)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    document.saveas(path)
    return path
