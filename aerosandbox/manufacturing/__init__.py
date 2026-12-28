"""
Manufacturing: what it takes to build an airplane designed in AeroSandbox, in model form and as a drawing package.

Used as ``import aerosandbox.manufacturing as mfg``. Everything here takes numbers: give it ``sol(airplane)`` after a
solve, and one airplane of a batch. Inputs are in SI units, as in the rest of AeroSandbox; drawings are in mm.
"""

from aerosandbox.manufacturing.outputs.drawings import (
    PAPER_SIZES,
    SCALES,
    Dimension,
    DrawingPackage,
    Sheet,
    ThreeView,
    TitleBlock,
    View,
)
from aerosandbox.manufacturing.hot_wire import HotWireCut, HotWireMachine, HotWireTemplate

__all__ = [
    "PAPER_SIZES",
    "SCALES",
    "Dimension",
    "DrawingPackage",
    "Sheet",
    "ThreeView",
    "TitleBlock",
    "View",
]
__all__ += ["HotWireCut", "HotWireMachine", "HotWireTemplate"]
