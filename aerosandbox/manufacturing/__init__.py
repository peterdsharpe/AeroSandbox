"""
Manufacturing: what it takes to build an airplane designed in AeroSandbox, in model form and as a drawing package.

Used as ``import aerosandbox.manufacturing as mfg``. Everything here takes numbers: give it ``sol(airplane)`` after a
solve, and one airplane of a batch. Inputs are in SI units, as in the rest of AeroSandbox; drawings are in mm or m (see
`DrawingStyle`), cut files and hot-wire files in mm.

Experimental: its names, arguments and results may change in any 5.x release.
"""

from aerosandbox.manufacturing.bill_of_materials import (
    BillOfMaterials as BillOfMaterials,
    bill_of_materials as bill_of_materials,
    compare_mass as compare_mass,
)
from aerosandbox.manufacturing.materials import STOCKS as STOCKS, Stock as Stock
from aerosandbox.manufacturing.outputs.cad import export_step as export_step, export_stl as export_stl
from aerosandbox.manufacturing.outputs.drawings import (
    PAPER_SIZES as PAPER_SIZES,
    SCALES as SCALES,
    Dimension as Dimension,
    DrawingPackage as DrawingPackage,
    DrawingStyle as DrawingStyle,
    Sheet as Sheet,
    ThreeView as ThreeView,
    TitleBlock as TitleBlock,
    View as View,
)
from aerosandbox.manufacturing.hot_wire import (
    HotWireCut as HotWireCut,
    HotWireMachine as HotWireMachine,
    HotWireTemplate as HotWireTemplate,
)

__all__ = [
    "BillOfMaterials",
    "STOCKS",
    "Stock",
    "bill_of_materials",
    "compare_mass",
    "export_step",
    "export_stl",
    "PAPER_SIZES",
    "SCALES",
    "Dimension",
    "DrawingPackage",
    "DrawingStyle",
    "Sheet",
    "ThreeView",
    "TitleBlock",
    "View",
]
__all__ += ["HotWireCut", "HotWireMachine", "HotWireTemplate"]
from aerosandbox.manufacturing.wing_structure import (
    TOUCHING as TOUCHING,
    ControlSurfaceSplit as ControlSurfaceSplit,
    Film as Film,
    JigTabs as JigTabs,
    Layer as Layer,
    LeadingEdge as LeadingEdge,
    Ribs as Ribs,
    ShearWeb as ShearWeb,
    Skin as Skin,
    Spar as Spar,
    SparCap as SparCap,
    TrailingEdge as TrailingEdge,
    WingStructure as WingStructure,
)

__all__ += [
    "TOUCHING",
    "ControlSurfaceSplit",
    "Film",
    "JigTabs",
    "Layer",
    "LeadingEdge",
    "Ribs",
    "ShearWeb",
    "Skin",
    "Spar",
    "SparCap",
    "TrailingEdge",
    "WingStructure",
]
from aerosandbox.manufacturing import jigs as jigs
from aerosandbox.manufacturing.jigs import IncidenceGauge as IncidenceGauge, Jigs as Jigs

__all__ += ["jigs", "IncidenceGauge", "Jigs"]

from aerosandbox.manufacturing.checks import CHECKS as CHECKS, Finding as Finding, Findings as Findings, check as check

__all__ += ["CHECKS", "Finding", "Findings", "check"]

from aerosandbox.manufacturing.outputs.cut_files import (
    NestedPart as NestedPart,
    StockSheet as StockSheet,
    nest as nest,
    write_dxf as write_dxf,
    write_svg as write_svg,
)

__all__ += ["NestedPart", "StockSheet", "nest", "write_dxf", "write_svg"]

from aerosandbox.manufacturing.outputs.drawings import (
    BillOfMaterialsSheet as BillOfMaterialsSheet,
    BoardPlan as BoardPlan,
    MassTable as MassTable,
    Notes as Notes,
    PartsAtScale as PartsAtScale,
    SectionView as SectionView,
    SparSchedule as SparSchedule,
    WingPlan as WingPlan,
)

__all__ += ["BillOfMaterialsSheet", "BoardPlan", "MassTable", "Notes", "PartsAtScale", "SectionView", "SparSchedule", "WingPlan"]
