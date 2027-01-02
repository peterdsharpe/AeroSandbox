"""
The bill of materials of an airplane's tree of parts, and the check of its masses against a sizing model's.

Experimental: its names, arguments and results may change in any 5.x release.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as onp

from aerosandbox._files import _to_write

if TYPE_CHECKING:
    from aerosandbox.geometry.airplane import Airplane
    from aerosandbox.weights.mass_properties import MassProperties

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


def compare_mass(
    airplane: "Airplane",
    model: "Mapping[str, float | MassProperties]",
    tolerance: float = 0.05,
    *,
    cg_tolerance: float = 0.01,
) -> list[dict[str, Any]]:
    """
    Compare the masses of the parts, group by group, with those of a sizing model; for a group given as
    `MassProperties`, also its center of gravity and inertias.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    airplane : Airplane
        The airplane, numbers of one airplane.
    model : dict
        The model's mass of each group [kg], such as `{"rib": 0.012, "spar_cap": 0.020}`, or its `asb.MassProperties`
        in airplane axes, such as `{"battery": asb.MassProperties(mass=0.02, x_cg=-0.08, z_cg=-0.01)}`. Give a number
        for a mass alone: `MassProperties(mass=m)` has its center of gravity at 0. A key that is the name of a wing
        stands for that wing's own mass. Numbers of one model (after a solve, `sol(model)`).
    tolerance : float
        How far, as a fraction of the model's mass, the parts' mass may differ; and for a group given as
        `MassProperties`, each of the airplane's inertias, as a fraction of it.
    cg_tolerance : float
        How far a group given as `MassProperties` may move the airplane's center of gravity along x, as a fraction of
        `airplane.c_ref`: 0.01 moves the static margin by 0.01. Moves along y and z are shown, not judged.

    Returns
    -------
    list[dict]
        A row for each group of the model or the parts: "group", "model mass [kg]", "parts mass [kg]", "difference"
        (relative to the model's mass), "within tolerance", and "note". The note names a double count: a model that
        gives a wing its own mass, where the wing also has parts with mass (its structure), which
        `airplane.mass_properties()` adds, too.

        A group given as `MassProperties` also has "model CG [m]", "parts CG [m]" (None without parts), "CG shift [m]":
        how far the airplane's center of gravity by the model moves where this group's parts are (without the group,
        if it has none), and "inertia change": the change in the airplane's Ixx, Iyy and Izz about it, as fractions of
        those of the airplane as drawn. The airplane by the model has the model's groups (one given as a number where
        its parts are) and those that only the parts have. A group that the model gives as a point mass, as sizing
        models often give a wing, is judged by what its mass and place do to the inertias, not by its own inertia.
        Its note says what is beyond a tolerance; "within tolerance" needs all to be within.

        With any `MassProperties`, a last row, of the group "total" (so no group may have that name), compares the
        model's own groups with the parts (with the model's groups that have none, as the model has them) by the same
        keys, each airplane's inertias about its own center of gravity; its "CG shift [m]" is the parts' center of
        gravity less the model's. Its note also counts the groups given as point masses, whose own inertias are not
        judged. A group given as a number that has no parts counts at the center of gravity on both sides. If the
        model's groups have no mass, the total has no difference, centers of gravity or inertias, and fails.
    """
    import aerosandbox.numpy as np
    from aerosandbox.geometry._common import numbers_only
    from aerosandbox.geometry.parts import Volume, _walk
    from aerosandbox.geometry.wing import Wing
    from aerosandbox.manufacturing.outputs.cad import _check
    from aerosandbox.weights.mass_properties import MassProperties

    what = "`mfg.compare_mass()`"

    def number(x: Any) -> Any:  # Numbers of CasADi, JAX and PyTorch without derivatives, as NumPy's; else the error
        library = np.library_of(x)
        value: Any = x
        if library is not None:
            if library == "unsolved":  # Matrices of numbers, not unknowns
                import casadi as cas

                value = x.toarray() if isinstance(x, cas.DM) else None
            else:
                value = None if np.needs_derivatives(x) else np.get_value(x)
            if value is None:
                numbers_only(x, what)
            x = onp.asarray(value)
            x = x.reshape(()) if library == "unsolved" and x.size == 1 else x  # CasADi's are 2D
        numbers_only(None, what, onp.shape(x))  # A batch
        return x

    model = {g: MassProperties(**{k: number(f) for k, f in vars(v).items()}) if isinstance(v, MassProperties)
             else number(v) for g, v in model.items()}  # fmt: skip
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
    rows: list[dict[str, Any]] = []
    for group in list(model) + [g for g in parts if g not in model]:
        model_mass, parts_mass = model.get(group), parts.get(group, 0.0)
        if isinstance(model_mass, MassProperties):
            model_mass = float(model_mass.mass)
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
    placed = {g: v for g, v in model.items() if isinstance(v, MassProperties)}
    if not placed:
        return rows
    if "total" in model or "total" in parts:
        raise ValueError(f"{what} names its last row 'total', which is also the name of a group: rename the group.")

    drawn: dict = {}  # The mass properties of the parts with mass, by group
    for volume in _check(airplane, what):
        m = volume.mass_properties()
        if m.mass > 0:
            drawn[volume.group] = drawn[volume.group] + m if volume.group in drawn else m
    masses = {g: v for g, v in model.items() if g not in placed and v is not None}  # Groups given as numbers
    unplaced = sum(v for g, v in masses.items() if g not in drawn)

    def whole(*located) -> MassProperties:  # Of those with mass (a sum of none: nothing, at 0)
        summed = sum((m for m in located if m is not None and m.mass != 0), start=MassProperties(mass=0))
        return summed + MassProperties(unplaced, *summed.xyz_cg) if unplaced else summed

    def seen(g, p: MassProperties) -> MassProperties:  # The parts of a group given as a point mass: a point mass
        return MassProperties(p.mass, *p.xyz_cg) if g in placed and placed[g].is_point_mass() else p

    scaled = [m * (masses[g] / m.mass) for g, m in drawn.items() if g in masses]
    by_model = whole(*placed.values(), *scaled, *(m for g, m in drawn.items() if g not in placed and g not in masses))
    by_parts = whole(*drawn.values(), *(m for g, m in placed.items() if g not in drawn))
    cg = onp.array(by_model.xyz_cg, dtype=float)
    limit = cg_tolerance * float(airplane.c_ref)

    def inertias(m: MassProperties | None, about) -> onp.ndarray:  # Ixx, Iyy, Izz [kg m^2] about a point
        return onp.zeros(3) if m is None else onp.diagonal(onp.array(m.get_inertia_tensor_about_point(*about), float))

    def judge(row: dict, moved: MassProperties, change, where: str = "where the parts are") -> None:
        row["CG shift [m]"] = shift = onp.array(moved.xyz_cg, dtype=float) - cg
        with onp.errstate(divide="ignore", invalid="ignore"):  # An airplane of no inertia: inf or NaN, which fail
            row["inertia change"] = change = change / inertias(by_parts, by_parts.xyz_cg)
        failed = [f"moves the airplane's center of gravity by {shift[0] * 1e3:+.2f} mm along x {where} (limit "
                  f"{limit * 1e3:.2f} mm, {cg_tolerance:.0%} of c_ref)"] if abs(shift[0]) > limit else []  # fmt: skip
        failed += [f"the model's {axis} is {1 - c:.1%} of the parts' (limit {1 - tolerance:.0%} to {1 + tolerance:.0%})"
                   for axis, c in zip(("Ixx", "Iyy", "Izz"), change) if not abs(c) <= tolerance]  # fmt: skip
        row["note"] = "; ".join([row["note"], *failed] if row["note"] else failed)
        row["within tolerance"] = row["within tolerance"] and not failed

    for row in rows:
        m, p = placed.get(row["group"]), drawn.get(row["group"])
        if m is not None:
            row["model CG [m]"] = onp.array(m.xyz_cg, dtype=float)
            row["parts CG [m]"] = None if p is None else onp.array(p.xyz_cg, dtype=float)
            moved = whole(by_model, p, -m)
            judge(row, moved, inertias(None if p is None else seen(row["group"], p), cg) - inertias(m, cg),
                  "without it" if p is None else "where its parts are")
    own = whole(*placed.values(), *scaled)  # The model's own groups
    mass, parts_mass = float(own.mass), float(by_parts.mass)
    total: dict[str, Any] = {"group": "total", "model mass [kg]": mass, "parts mass [kg]": parts_mass,
                              "difference": None, "within tolerance": False, "note": "the model's groups have no mass",
                              "model CG [m]": None, "parts CG [m]": onp.array(by_parts.xyz_cg, dtype=float),
                              "CG shift [m]": None, "inertia change": None}  # fmt: skip
    if mass > 0:
        cg = onp.array(own.xyz_cg, dtype=float)
        total.update({"difference": (parts_mass - mass) / mass, "note": "", "model CG [m]": cg,
                      "within tolerance": abs(parts_mass - mass) <= tolerance * mass})  # fmt: skip
        as_seen = whole(*(seen(g, p) for g, p in drawn.items()), *(m for g, m in placed.items() if g not in drawn))
        judge(total, by_parts, inertias(as_seen, as_seen.xyz_cg) - inertias(own, own.xyz_cg))
        points = sum(1 for m in placed.values() if m.mass != 0 and m.is_point_mass())
        if points:
            told = (f"{points} groups are point masses in the model: their own inertias are not judged" if points > 1
                    else "1 group is a point mass in the model: its own inertia is not judged")  # fmt: skip
            total["note"] = "; ".join(filter(None, [total["note"], told]))
    rows.append(total)
    return rows
