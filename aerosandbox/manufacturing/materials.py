"""
What parts are made from: `Stock`, a material in one form as it is sold, and a small library of typical stocks.

The numbers of the library are typical: the density of balsa varies by a factor of three between sheets, and that of
cloth and film by brand. Weigh yours, and make a `Stock` of your own numbers.

Experimental: its names, arguments and results may change in any 5.x release.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, get_args

from aerosandbox.common import AeroSandboxObject, _Default

if TYPE_CHECKING:
    from aerosandbox.structures.sections import Material

_Form = Literal["sheet", "strip", "rod", "tube", "block", "cloth", "film", "filament"]
_FORMS = get_args(_Form)
"""The forms of stock."""
_Family = Literal["wood", "composite", "foam", "metal", "plastic", "film"]
_FAMILIES = get_args(_Family)
"""What stock is made of, for the patterns of drawings (`mfg.DrawingStyle`)."""


class Stock(AeroSandboxObject):
    """
    A material in one form as it is sold: a sheet, strip, rod, tube, block, cloth, film, or filament.

    Give it to a part (`asb.Volume(stock=...)`) for its density and color, and use its sizes for the part's shape, such
    as `asb.Extrusion(thickness=stock.thickness)`.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    name : str
        A name, as on the bill of materials, such as "balsa sheet 1/16 in, medium".
    form : str
        One of "sheet", "strip", "rod", "tube", "block", "cloth", "film", "filament".
    density : float
        Its mass per volume [kg/m^3]. For cloth and film, that of their material, so that a part as thick as
        `thickness` has the areal density.
    thickness : float | None
        The thickness of a sheet, strip, film or cloth [m] (of cloth: its areal density over its density).
    width : float | None
        The width of a strip [m].
    diameter : float | None
        The diameter of a rod, tube or filament [m].
    inner_diameter : float | None
        The inner diameter of a tube [m].
    sold_as : tuple | float | None
        The size as sold [m]: (length, width) of a sheet, cloth or film, the length of a strip, rod or tube, or
        (length, width, height) of a block.
    grain : str | None
        The direction of the grain, if it has one, such as "length" (along the sheet's length).
    color : str | tuple | None
        Its color in CAD and 3D renders. Drawings color a part by its kind instead (`mfg.DrawingStyle`).
    family : str | None
        What it is made of, for the patterns of drawings: one of "wood", "composite", "foam", "metal", "plastic",
        "film"; None: no pattern.
    material : aerosandbox.structures.Material | None
        Its stiffness and strength, for the structural models, so that they and the parts share one source of numbers.
    areal_density : float | None
        The mass per area of cloth and film [kg/m^2], as sold (g/m^2 / 1000).
    source : str
        Where the numbers come from.
    min_wall : float | None
        The thinnest wall that its process makes well [m], for a part printed or molded from it, such as two lines of a
        0.4 mm nozzle, 0.8 mm: `mfg.check()` finds thinner walls ('too thin'). None: not checked.
    """

    thickness = _Default(lambda self: None if self.areal_density is None else self.areal_density / self.density)

    def __init__(
        self,
        name: str,
        form: _Form,
        density: float,
        *,
        thickness: float | None = None,
        width: float | None = None,
        diameter: float | None = None,
        inner_diameter: float | None = None,
        sold_as=None,
        grain: str | None = None,
        color: str | tuple | None = None,
        material: "Material | None" = None,
        areal_density: float | None = None,
        source: str = "",
        family: _Family | None = None,
        min_wall: float | None = None,
    ):
        if form not in _FORMS:
            raise ValueError(f"`form` must be one of {_FORMS}, not {form!r}.")
        if family is not None and family not in _FAMILIES:
            raise ValueError(f"`family` must be one of {_FAMILIES} or None, not {family!r}.")
        self.name = name
        self.form = form
        self.density = density
        self.thickness = thickness
        self.width = width
        self.diameter = diameter
        self.inner_diameter = inner_diameter
        self.sold_as = sold_as
        self.grain = grain
        self.color = color
        self.material = material
        self.areal_density = areal_density
        self.source = source
        self.family = family
        if min_wall is not None:
            self.min_wall = min_wall

    min_wall = None  # Also for a `Stock` saved before it could be given

    def __repr__(self) -> str:
        return f"Stock '{self.name}' ({self.form}, {self.density:g} kg/m^3)"


_INCH = 0.0254
_BALSA_SOURCE = (
    "typical; weigh yours. Balsa grades by density: light 96, medium 160, heavy 240 kg/m^3 (6, 10 and 15 lb/ft^3), "
    "as sold in 36 x 3 in sheets; Lucky Model and Specialized Balsa grade charts."
)
_CARBON_SOURCE = (
    "typical; weigh yours. Pultruded carbon/epoxy, about 60% fiber by volume: 1550 to 1600 kg/m^3 (e.g. CST, "
    "Goodwinds data sheets); sold in 1 m lengths."
)


def _balsa(inches: str, density: float, grade: str) -> Stock:
    numerator, denominator = inches.split("/")
    return Stock(
        f"balsa sheet {inches} in, {grade}", "sheet", density, thickness=int(numerator) / int(denominator) * _INCH,
        sold_as=(36 * _INCH, 3 * _INCH), grain="length", color="#e6cc99", source=_BALSA_SOURCE,
        family="wood",
    )  # fmt: skip


def _cloth(name: str, grams_per_square_meter: float, density: float, color: str, source: str) -> Stock:
    return Stock(
        name, "cloth", density, areal_density=grams_per_square_meter / 1000, sold_as=(1.0, 1.0), color=color,
        source=source, family="composite",
    )  # fmt: skip


_CLOTH_SOURCE = "typical; weigh yours. Areal weight as sold (dry); fiber density: E-glass 2540, carbon 1780 kg/m^3."
_FOAM_SOURCE = "typical; weigh yours. Manufacturers' nominal densities (e.g. EPS 20 kg/m^3 grade, Styrofoam/Depron XPS)."
_PLASTIC_SOURCE = ("typical; weigh yours. Solid density of the filament (PLA 1240, PETG 1270 kg/m^3), 1.75 mm; thinnest wall "
                   "two lines of a 0.4 mm nozzle.")

STOCKS: dict[str, Stock] = {
    s.name: s
    for s in [
        _balsa("1/32", 160, "medium"),
        _balsa("1/16", 96, "light"),
        _balsa("1/16", 160, "medium"),
        _balsa("1/16", 240, "heavy"),
        _balsa("3/32", 160, "medium"),
        _balsa("1/8", 160, "medium"),
        Stock("balsa strip 3 x 3 mm, medium", "strip", 160, thickness=3e-3, width=3e-3, sold_as=36 * _INCH,
              grain="length", color="#e6cc99", source=_BALSA_SOURCE, family="wood"),
        Stock("plywood, birch, 1.5 mm", "sheet", 680, thickness=1.5e-3, sold_as=(0.3, 0.3), color="#d2b48c",
              source="typical; weigh yours. Aircraft birch plywood 630 to 720 kg/m^3.", family="wood"),
        Stock("plywood, poplar, 3 mm", "sheet", 450, thickness=3e-3, sold_as=(0.3, 0.6), color="#d9c08c",
              source="typical; weigh yours. Lite-ply (poplar) 400 to 500 kg/m^3.", family="wood"),
        Stock("carbon strip 0.3 x 3 mm", "strip", 1550, thickness=0.3e-3, width=3e-3, sold_as=1.0, grain="length",
              color="#222222", source=_CARBON_SOURCE, family="composite"),
        Stock("carbon strip 0.5 x 5 mm", "strip", 1550, thickness=0.5e-3, width=5e-3, sold_as=1.0, grain="length",
              color="#222222", source=_CARBON_SOURCE, family="composite"),
        Stock("carbon rod 1 mm", "rod", 1550, diameter=1e-3, sold_as=1.0, grain="length", color="#222222",
              source=_CARBON_SOURCE, family="composite"),
        Stock("carbon rod 2 mm", "rod", 1550, diameter=2e-3, sold_as=1.0, grain="length", color="#222222",
              source=_CARBON_SOURCE, family="composite"),
        Stock("carbon tube 6 x 4 mm", "tube", 1550, diameter=6e-3, inner_diameter=4e-3, sold_as=1.0, grain="length",
              color="#222222", source=_CARBON_SOURCE, family="composite"),
        Stock("carbon tube 10 x 8 mm", "tube", 1550, diameter=10e-3, inner_diameter=8e-3, sold_as=1.0, grain="length",
              color="#222222", source=_CARBON_SOURCE, family="composite"),
        _cloth("glass cloth 25 g/m^2", 25, 2540, "#f0f0e8", _CLOTH_SOURCE),
        _cloth("glass cloth 48 g/m^2", 48, 2540, "#f0f0e8", _CLOTH_SOURCE),
        _cloth("glass cloth 80 g/m^2", 80, 2540, "#f0f0e8", _CLOTH_SOURCE),
        _cloth("carbon cloth 93 g/m^2", 93, 1780, "#333333", _CLOTH_SOURCE),
        _cloth("carbon cloth 160 g/m^2", 160, 1780, "#333333", _CLOTH_SOURCE),
        Stock("EPS foam 20 kg/m^3", "block", 20, sold_as=(1.0, 0.5, 0.1), color="#ffffff", source=_FOAM_SOURCE, family="foam"),
        Stock("EPS foam 30 kg/m^3", "block", 30, sold_as=(1.0, 0.5, 0.1), color="#f8f8f8", source=_FOAM_SOURCE, family="foam"),
        Stock("XPS foam 33 kg/m^3", "block", 33, sold_as=(1.25, 0.6, 0.05), color="#8fc1e3", source=_FOAM_SOURCE, family="foam"),
        Stock("XPS foam sheet 6 mm (Depron)", "sheet", 40, thickness=6e-3, sold_as=(0.8, 0.45), color="#f5f5f5",
              source=_FOAM_SOURCE, family="foam"),
        Stock("covering film 50 g/m^2", "film", 1390, areal_density=0.050, sold_as=(2.0, 0.64), color="#ff4040",
              source="typical; weigh yours. Iron-on polyester film with adhesive, 40 to 60 g/m^2 (e.g. Oracover).", family="film"),
        Stock("covering film 30 g/m^2 (light)", "film", 1390, areal_density=0.030, sold_as=(2.0, 0.64),
              color="#ffe040", source="typical; weigh yours. Light iron-on film, 25 to 35 g/m^2 (e.g. Oracover Light).", family="film"),
        Stock("PLA filament 1.75 mm", "filament", 1240, diameter=1.75e-3, color="#a0a0ff", source=_PLASTIC_SOURCE, family="plastic", min_wall=0.8e-3),
        Stock("PETG filament 1.75 mm", "filament", 1270, diameter=1.75e-3, color="#60a060", source=_PLASTIC_SOURCE, family="plastic", min_wall=0.8e-3),
    ]
}  # fmt: skip
"""Typical stocks, by name; each value is typical, with its source: weigh yours."""
