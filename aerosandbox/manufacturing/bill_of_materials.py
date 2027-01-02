"""
The bill of materials of an airplane's tree of parts, and the check of its masses against a sizing model's.

Experimental: its names, arguments and results may change in any 5.x release.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aerosandbox._files import _to_write

if TYPE_CHECKING:
    from aerosandbox.geometry.airplane import Airplane

_COLUMNS = (
    "name",
    "group",
    "stock",
    "shape",
    "area [m^2]",
    "thickness [m]",
    "length [m]",
    "count",
    "unit mass [kg]",
    "total mass [kg]",
)


class BillOfMaterials:
    """
    The parts of an airplane, one row for each part as given (its mirror twins counted with it), with the columns:
    its name, group, stock, shape, size (the area and thickness of a shape that has them, such as a flat part,
    and the length of one that has a `length()`, such as a swept one),
    count, and unit and total mass: "name", "group", "stock", "shape", "area [m^2]", "thickness [m]", "length [m]",
    "count", "unit mass [kg]", "total mass [kg]".

    Its rows are dictionaries (`bom.rows`, or `for row in bom`); `bom["total mass [kg]"]` is a column; `str(bom)` is a
    table; `to_csv()` writes one.

    It counts parts, not stock: the sheets and lengths to buy come from `mfg.nest()`, for every stock (`len()` of its
    result), which places the parts on them.

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, column: str) -> list:
        return [row[column] for row in self.rows]

    def total_mass(self) -> float:
        """The mass of all parts [kg]."""
        return sum(row["total mass [kg]"] for row in self.rows)

    def mass_by_group(self) -> dict:
        """The mass of the parts of each group [kg], by group (None for parts without one)."""
        masses: dict = {}
        for row in self.rows:
            masses[row["group"]] = masses.get(row["group"], 0.0) + row["total mass [kg]"]
        return masses

    def to_csv(self, path: str | Path) -> None:
        """Write the table as CSV."""
        with open(_to_write(path), "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=_COLUMNS)
            writer.writeheader()
            writer.writerows(self.rows)

    def __str__(self) -> str:
        def text(x) -> str:
            return "" if x is None else f"{x:.6g}" if isinstance(x, float) else str(x)

        table = [list(_COLUMNS)] + [[text(row[c]) for c in _COLUMNS] for row in self.rows]
        widths = [max(len(line[i]) for line in table) for i in range(len(_COLUMNS))]
        return "\n".join("  ".join(cell.ljust(w) for cell, w in zip(line, widths)).rstrip() for line in table)

    def __repr__(self) -> str:
        return f"BillOfMaterials ({len(self.rows)} rows, {self.total_mass():.6g} kg)\n{self}"


def bill_of_materials(airplane: "Airplane") -> BillOfMaterials:
    """
    The bill of materials of an airplane: each `Volume` of its tree as a row, with its mirror twins in its count. Its
    total mass is that of `airplane.mass_properties()` (whose wings and fuselages have no mass of their own).

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    airplane : Airplane
        The airplane, numbers of one airplane (after a solve, `sol(airplane)`).
    """
    from aerosandbox.geometry.parts import _source
    from aerosandbox.manufacturing.outputs.cad import _check

    rows: dict[int, dict[str, Any]] = {}
    for volume in _check(airplane, "`mfg.bill_of_materials()`"):
        mass = float(volume.mass_properties().mass)
        row = rows.get(id(_source(volume)))
        if row is not None:
            row["count"] += 1
            row["total mass [kg]"] += mass
            continue
        shape = volume._get_shape()
        rows[id(_source(volume))] = {
            "name": volume.name,
            "group": volume.group,
            "stock": None if volume.stock is None else volume.stock.name,
            "shape": type(shape).__name__,
            "area [m^2]": shape.area() if callable(getattr(shape, "area", None)) else None,
            "thickness [m]": getattr(shape, "thickness", None),
            "length [m]": shape.length() if callable(getattr(shape, "length", None)) else None,
            "count": 1,
            "unit mass [kg]": mass,
            "total mass [kg]": mass,
        }
    return BillOfMaterials(list(rows.values()))


def compare_mass(airplane: "Airplane", model: dict, tolerance: float = 0.05) -> list[dict[str, Any]]:
    """
    Compare the masses of the parts, group by group, with those of a sizing model.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    airplane : Airplane
        The airplane, numbers of one airplane.
    model : dict
        The model's mass of each group [kg], such as `{"rib": 0.012, "spar_cap": 0.020}`. A key that is the name of a
        wing stands for that wing's own mass.
    tolerance : float
        How far, as a fraction of the model's mass, the parts' mass may differ.

    Returns
    -------
    list[dict]
        A row for each group of the model or the parts: "group", "model mass [kg]", "parts mass [kg]", "difference"
        (relative to the model's mass), "within tolerance", and "note". The note names a double count: a model that
        gives a wing its own mass, where the wing also has parts with mass (its structure), which
        `airplane.mass_properties()` adds, too.
    """
    from aerosandbox.geometry.parts import Volume, _walk
    from aerosandbox.geometry.wing import Wing

    parts = bill_of_materials(airplane).mass_by_group()
    structure = {
        part.name: sum(
            1
            for v in _walk(part.parts)
            if (isinstance(v, Volume) and (v.mass or v.density or v.stock)) or hasattr(v, "_volumes_in")  # A structure
        )
        for part in _walk(airplane.parts)
        if isinstance(part, Wing)
    }
    for part in _walk(airplane.parts):  # A placed airplane's structures lie beside their wings, which they keep
        wing = getattr(part, "_wing", None)
        if hasattr(part, "_volumes_in") and wing is not None:
            structure[wing.name] = structure.get(wing.name, 0) + 1
    rows = []
    for group in list(model) + [g for g in parts if g not in model]:
        model_mass, parts_mass = model.get(group), parts.get(group, 0.0)
        difference = None if not model_mass else (parts_mass - model_mass) / model_mass
        note = ""
        if group in model and structure.get(group):
            note = (
                f"double count: the model gives the wing '{group}' its own mass, and the wing has "
                f"{structure[group]} parts with mass, which the airplane's mass adds, too"
            )
        rows.append({
            "group": group,
            "model mass [kg]": model_mass,
            "parts mass [kg]": parts_mass,
            "difference": difference,
            "within tolerance": difference is not None and abs(difference) <= tolerance and not note,
            "note": note,
        })  # fmt: skip
    return rows
