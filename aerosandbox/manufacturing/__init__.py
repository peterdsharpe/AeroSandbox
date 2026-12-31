"""
Manufacturing: what it takes to build an airplane designed in AeroSandbox, in model form and as a drawing package.

Used as ``import aerosandbox.manufacturing as mfg``. Everything here takes numbers: give it ``sol(airplane)`` after a
solve, and one airplane of a batch. Inputs are in SI units, as in the rest of AeroSandbox; drawings are in mm or m (see
`DrawingStyle`), cut files and hot-wire files in mm.

Experimental: its names, arguments and results may change in any 5.x release.
"""

from aerosandbox.manufacturing.bill_of_materials import BillOfMaterials, bill_of_materials, compare_mass
from aerosandbox.manufacturing.materials import STOCKS, Stock
from aerosandbox.manufacturing.outputs.cad import export_step, export_stl
from aerosandbox.manufacturing.outputs.drawings import (
    PAPER_SIZES,
    SCALES,
    Dimension,
    DrawingPackage,
    DrawingStyle,
    Sheet,
    ThreeView,
    TitleBlock,
    View,
)
from aerosandbox.manufacturing.hot_wire import HotWireCut, HotWireMachine, HotWireTemplate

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
    TOUCHING,
    ControlSurfaceSplit,
    Film,
    JigTabs,
    Layer,
    LeadingEdge,
    Ribs,
    ShearWeb,
    Skin,
    Spar,
    SparCap,
    TrailingEdge,
    WingStructure,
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
from aerosandbox.manufacturing import jigs
from aerosandbox.manufacturing.jigs import IncidenceGauge, Jigs

__all__ += ["jigs", "IncidenceGauge", "Jigs"]

from aerosandbox.manufacturing.checks import CHECKS, Finding, Findings, check

__all__ += ["CHECKS", "Finding", "Findings", "check"]

from aerosandbox.manufacturing.outputs.cut_files import NestedPart, StockSheet, nest, write_dxf, write_svg

__all__ += ["NestedPart", "StockSheet", "nest", "write_dxf", "write_svg"]

from aerosandbox.manufacturing.outputs.drawings import (
    BillOfMaterialsSheet,
    BoardPlan,
    MassTable,
    Notes,
    PartsAtScale,
    SectionView,
    SparSchedule,
    WingPlan,
)

__all__ += ["BillOfMaterialsSheet", "BoardPlan", "MassTable", "Notes", "PartsAtScale", "SectionView", "SparSchedule", "WingPlan"]
