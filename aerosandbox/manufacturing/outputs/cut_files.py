"""
Cut files of an airplane's flat parts: the parts of one stock nested on sheets of it as sold, each part's grain along
the sheet's, and written as SVG or DXF in mm, cut and score lines and text apart, with a 50 mm calibration square beside
each sheet, since programs that import them differ in their DPI.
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
_TEXT_HEIGHT = 2.5  # [mm] Of the labels
_CALIBRATION = 50.0  # [mm] The side of the calibration square
_MARGIN = 10.0  # [mm] Between a sheet, its title and its calibration square, and between sheets


def _apply(transform: onp.ndarray, points) -> onp.ndarray:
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
    """

    def __init__(self, name: str, shape: "Extrusion", transform):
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
    One sheet of a stock as sold (`stock.sold_as`: its length, along x, and its width), with the parts nested on it.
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


def _sheet_size(stock: "Stock") -> tuple[float, float]:
    size = stock.sold_as
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError(
            f"Cut files need a stock sold in sheets, whose `sold_as` is (length, width), but '{stock.name}' is sold as "
            f"{size!r}."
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


def nest(volumes: Iterable["Volume"], stock: "Stock", gap: float = 0.5e-3) -> list[StockSheet]:
    """
    Nest the flat parts of one stock on sheets of it as sold, by a greedy bottom-left fill: each part, the largest
    first, goes on the first sheet where it fits, as near the sheet's start (x = 0, along its length) as it goes, then
    as near its side (y = 0), then a new sheet.

    The flat parts are the volumes of `stock` whose shape is an `asb.Extrusion`, or an `asb.FormedSheet`, whose flat
    pattern is cut; other shapes are left out. A mirror twin is a part of its own, cut as the mirror image. A stock with
    a grain (`stock.grain`, "length" or "width") turns each part so that its grain runs along the sheet's, by 0 or 180
    degrees; one without turns them by 0, 90, 180 or 270 degrees.

    Parameters
    ----------
    volumes : Iterable[Volume]
        The parts, placed: `airplane.volumes`, of an airplane of numbers (after a solve, `sol(airplane)`).
    stock : Stock
        The stock to nest, sold in sheets: `stock.sold_as` is (length, width) [m].
    gap : float
        The least distance between two parts [m], for the kerf. Parts may reach the sheet's edges.

    Returns
    -------
    list[StockSheet]
        The sheets, each with its parts.
    """
    from aerosandbox.geometry.common import numbers_only

    what = "`mfg.nest()`"
    volumes = list(volumes)
    numbers_only(volumes, what)
    for volume in volumes:
        batch = onp.shape(volume._xyz)[:-1] if volume._xyz is not None else ()
        if batch:
            numbers_only(None, what, batch)
    if not gap >= 0:
        raise ValueError(f"The gap must be zero or more, not {gap}.")
    length, width = _sheet_size(stock)
    if stock.grain is not None and stock.grain not in _GRAIN_DEG:
        raise ValueError(f"A sheet's grain runs along its {' or '.join(_GRAIN_DEG)}, not {stock.grain!r}.")
    with optional_package("cad"):
        import shapely

    items = []
    for name, shape, mirror in _flat_parts(volumes, stock):
        if stock.grain is None:
            turns = [_turn(angle) @ mirror for angle in (0.0, 90.0, 180.0, 270.0)]
        else:
            g = mirror[:2, :2] @ onp.asarray(shape.grain, dtype=float)
            angle = _GRAIN_DEG[stock.grain] - onp.degrees(onp.arctan2(g[1], g[0]))
            turns = [_turn(angle) @ mirror, _turn(angle + 180.0) @ mirror]
        options = []
        for turn in turns:  # Each turned and moved so that its bounds start at (0, 0)
            ring = _apply(turn, shape.outline)
            lo, hi = ring.min(axis=0), ring.max(axis=0)
            placed = _moved(*-lo) @ turn
            polygon = shapely.Polygon(_apply(placed, shape.outline), [_apply(placed, h) for h in shape.holes])
            options.append((placed, hi - lo, polygon))
        fitting = [o for o in options if o[1][0] <= length + _TOLERANCE and o[1][1] <= width + _TOLERANCE]
        if not fitting:
            along, across = options[0][1] * 1e3
            turned = "with its grain along the sheet's" if stock.grain is not None else "in each turn of 90 degrees"
            raise ValueError(
                f"The part '{name}' is {along:.1f} x {across:.1f} mm (along the sheet's length x across it), larger "
                f"than a sheet of '{stock.name}', {length * 1e3:.1f} x {width * 1e3:.1f} mm, {turned}."
            )
        items.append((name, shape, fitting))
    items.sort(key=lambda item: -max(o[1][0] * o[1][1] for o in item[2]))

    sheets: list[tuple[list[NestedPart], list]] = []  # Each: its parts, and their polygons
    for name, shape, fitting in items:
        candidates = [*sheets, ([], [])]  # The sheets so far, then a new one, which it fits
        k, found = 0, _position(fitting, candidates[0][1], length, width, gap)
        while found is None:
            k += 1
            found = _position(fitting, candidates[k][1], length, width, gap)
        parts, polygons = candidates[k]
        if k == len(sheets):
            sheets.append((parts, polygons))
        transform, polygon = found
        parts.append(NestedPart(name, shape, transform))
        polygons.append(polygon)
    return [StockSheet(stock, parts) for parts, _ in sheets]


def _position(options: list, polygons: list, length: float, width: float, gap: float) -> tuple | None:
    """
    The bottom-left place of a part among the polygons on a sheet, in its best turn: (its transform, its polygon there),
    or None. The places tried are the sheet's corner and a gap past the others' bounds, the least x first, then the
    least y; from the first that is clear, the part slides toward y = 0, then toward x = 0, as far as it stays clear (to
    `_SLIDE`). Of the turns, the one that ends nearest x = 0, then y = 0, is kept.
    """
    import shapely

    tree = shapely.STRtree(polygons)
    bounds = shapely.bounds(onp.array(polygons, dtype=object)).reshape(-1, 4)

    best = None
    for placed, (w, h), polygon in options:

        def clear(at) -> bool:
            moved = shapely.transform(polygon, lambda p: p + at)
            near = tree.query(moved, predicate="dwithin", distance=gap)
            return not len(near) or bool(onp.all(shapely.distance(moved, tree.geometries[near]) >= gap - _TOLERANCE))

        xs = onp.unique(onp.concatenate([[0.0], bounds[:, 2] + gap]))
        ys = onp.unique(onp.concatenate([[0.0], bounds[:, 3] + gap]))
        xs, ys = xs[xs + w <= length + _TOLERANCE], ys[ys + h <= width + _TOLERANCE]
        for x in xs:
            if best is not None and x > best[0][0]:
                break
            y = next((y for y in ys if clear(onp.array([x, y]))), None)
            if y is None:
                continue
            at = onp.array([x, y])
            for axis in (1, 0):  # Down, then left: straight to the edge if clear there, else by bisection
                edge = at.copy()
                edge[axis] = 0.0
                if clear(edge):
                    at = edge
                    continue
                blocked = 0.0
                while at[axis] - blocked > _SLIDE:
                    middle = at.copy()
                    middle[axis] = (at[axis] + blocked) / 2
                    if clear(middle):
                        at = middle
                    else:
                        blocked = middle[axis]
            if best is None or tuple(at) < tuple(best[0]):
                best = (at, placed, polygon)
            break
    if best is None:
        return None
    at, placed, polygon = best
    return _moved(*at) @ placed, shapely.transform(polygon, lambda p: p + at)


##### Writers


class _Drawing:
    """
    What a cut file draws, in mm, the sheets one above another from the first, each with its parts, its outline and a
    title above it, and below it the calibration square, labeled.
    """

    def __init__(self, sheets: "StockSheet | Sequence[StockSheet]"):
        sheets = [sheets] if isinstance(sheets, StockSheet) else list(sheets)
        self.sheets = sheets
        self.parts: list[tuple[str, list[onp.ndarray]]] = []  # Each part's name, and its outline and holes
        self.score: list[onp.ndarray] = []
        self.lines: list[onp.ndarray] = []  # The sheets' outlines
        self.squares: list[onp.ndarray] = []  # The calibration squares
        self.labels: list[tuple[str, float, float]] = []  # Each text and its middle
        y0, right = 0.0, 0.0
        for k, sheet in enumerate(sheets):
            length, width = (1e3 * s for s in sheet.size)
            y0 += _MARGIN + _CALIBRATION + _MARGIN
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
            y0 += width + _MARGIN
            right = max(right, length)
        self.lower_left = (-_MARGIN, 0.0)
        self.upper_right = (right + _MARGIN, y0)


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
    programs differ in their DPI. The text is SVG text: some cutting programs leave it out.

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
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")
    return path


def write_dxf(sheets: "StockSheet | Sequence[StockSheet]", path: str | Path) -> Path:
    """
    Write nested sheets (`mfg.nest()`) as one DXF file (R2010) in mm, the sheets one above another, on the layers CUT
    (each part's outline, then its holes, as closed polylines), SCORE (its marks) and TEXT (each part's name on it, each
    sheet's outline and title, and below each sheet a 50 mm calibration square, labeled: measure it after importing).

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
    document.saveas(path)
    return path
