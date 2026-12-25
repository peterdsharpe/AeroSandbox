"""
Checks that the API reference (`reference.yml`) has every public name of AeroSandbox, and no name that does
not exist. Run it with `pytest docs/test_reference.py`, or as a script to print what is missing.

Public is what a module defines at its top level without a leading underscore, except for `NOT_SHOWN`.
"""

import ast
import importlib
from pathlib import Path

import numpy
import yaml

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.tools import units

ROOT = Path(asb.__file__).parent

# Modules (with all their submodules) and names that users can import, but that are not in the reference
NOT_SHOWN = {
    "aerodynamics.aero_3D.aero_buildup_submodels": "Parts of AeroBuildup.",
    "aerodynamics.aero_3D.linear_potential_flow": "An unfinished analysis.",
    "aerodynamics.aero_3D.lifting_line.tall": "A small helper, like the next five.",
    "aerodynamics.aero_3D.lifting_line.wide": "",
    "aerodynamics.aero_3D.nonlinear_lifting_line.tall": "",
    "aerodynamics.aero_3D.nonlinear_lifting_line.wide": "",
    "aerodynamics.aero_3D.vortex_lattice_method.tall": "",
    "aerodynamics.aero_3D.vortex_lattice_method.wide": "",
    "atmosphere.thermodynamics.gas.universal_gas_constant": "The same as `gas_constant_universal`.",
    "geometry.airfoil.airfoil_database": "A script for the maintenance of the database.",
    "geometry.airfoil.default_airfoil_aerodynamics": "Deprecated as a whole, and used by nothing.",
    "geometry.airplane_readers": "Behind `Airplane.from_AVL()`, `Airplane.from_XFLR5()`, and those of `MassProperties`.",
    "geometry.mesh_utilities": "Behind the `mesh_body()` and `draw()` methods.",
    "geometry.openvsp_io": "Behind `Airplane.export_OpenVSP_vspscript()`.",
    "library.aerodynamics.high_lift.HighLiftDevice": "A type hint.",
    "library.power_nuclear_rtg.c": "A constant within the model, like the next four.",
    "library.power_nuclear_rtg.helium_4_mass_amu": "",
    "library.power_nuclear_rtg.pb_206_mass_amu": "",
    "library.power_nuclear_rtg.po_210_half_life": "",
    "library.power_nuclear_rtg.po_210_mass_amu": "",
    "numpy.array.OrderACF": "A type hint, like the next two.",
    "numpy.array.OrderKACF": "",
    "numpy.determine_type.F": "",
    "numpy.integrate_discrete": "Parts of `np.integrate_discrete_intervals()`, which is in `aerosandbox.numpy` itself.",
    "tools.inspect_tools": "Behind the names in the messages of `Opti`.",
    "tools.pretty_plots.labellines.utils": "Behind `labelLines()`.",
    "tools.pretty_plots.threedim.preset_view_angles": "`set_preset_3d_view_angle()` says which names it has.",
    "tools.pretty_plots.utilities": "Behind `plot_smooth()` and `plot_with_bootstrapped_uncertainty()`.",
    "tools.sympy_interactive": "Two helpers for derivations; needs SymPy, which AeroSandbox does not install.",
    "tools.webplotdigitizer_reader.remove_nan_rows": "A part of `read_webplotdigitizer_csv()`, like the next one.",
    "tools.webplotdigitizer_reader.string_to_float": "",
    "tools.units": "The page of the module names them: see `test_units()`.",
    "visualization.plotly_Figure3D.reflect_over_XZ_plane": "A copy of `asb.reflect_over_XZ_plane()`.",
}
# In these modules, only the functions are public: the data at the top level belongs to the models.
ONLY_FUNCTIONS = {"library.propulsion_small_solid_rocket", "library.winds"}


def get_shown_names() -> list[str]:
    """Get the full names in the reference, without `aerosandbox.` in front."""
    text = (Path(__file__).parent / "reference.yml").read_text(encoding="utf-8")
    names = []

    def visit(entries: list, package: str) -> None:
        for entry in entries:
            if isinstance(entry, str):
                names.append(package + entry)
            elif "path" in entry:  # A page with several names
                visit(entry["contents"], package)
            else:
                names.append(package + entry["name"])

    for section in yaml.safe_load(text)["reference"]["sections"]:
        package = section.get("package", "aerosandbox").removeprefix("aerosandbox")
        visit(section.get("contents", []), (package + ".").lstrip("."))
    return names


def get_shown_object(name: str) -> object:
    """Get the object with this full name, such as "library.costs.some_function"."""
    obj = asb
    module = "aerosandbox"
    for part in name.split("."):
        module += f".{part}"
        if not hasattr(obj, part):
            importlib.import_module(module)
        obj = getattr(obj, part)
    return obj


def get_public_names() -> list[tuple[str, str]]:
    """Get all functions, classes, and data that the modules define, as (module, name)."""
    names = []
    for file in sorted(ROOT.rglob("*.py")):
        parts = file.relative_to(ROOT).with_suffix("").parts
        if any(
            part.startswith(("_", ".", "test_"))
            and part != "__init__"
            or part.endswith("_derivations")
            or part in ("ignore", "conftest")
            for part in parts
        ):
            continue
        module = ".".join(part for part in parts if part != "__init__")
        for node in ast.parse(file.read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                defined = [node.name]
            elif isinstance(node, ast.Assign) and module not in ONLY_FUNCTIONS:
                defined = [t.id for t in node.targets if isinstance(t, ast.Name)]
            else:
                defined = []
            names += [(module, name) for name in defined if not name.startswith("_")]
    return names


def is_hidden(module: str, name: str, hidden: str) -> bool:
    return f"{module}.{name}.".startswith(f"{hidden}.")


def get_missing_names() -> list[str]:
    """Get the public names that the reference does not have, also not under a shorter address."""
    shown = {(n.split(".")[-1], id(get_shown_object(n))) for n in get_shown_names()}
    return [
        f"{module}.{name}"
        for module, name in get_public_names()
        if not any(is_hidden(module, name, hidden) for hidden in NOT_SHOWN)
        and (
            name,
            id(
                getattr(
                    importlib.import_module(f"aerosandbox.{module}".rstrip(".")), name
                )
            ),
        )
        not in shown
    ]


def test_all_public_names_are_shown():
    assert get_missing_names() == []


def test_names_are_unique():
    names = get_shown_names()
    assert len(names) == len(set(names))


def test_names_exist():
    for name in get_shown_names():
        get_shown_object(name)


def test_top_level_names_are_shown_as_such():
    """What is in `asb` itself must not be in the reference under a longer name."""
    shown = get_shown_names()
    for name, obj in vars(asb).items():
        if getattr(obj, "__module__", "").startswith("aerosandbox"):
            assert name in shown


def test_exceptions_are_needed():
    names = get_public_names()
    for hidden in NOT_SHOWN:
        assert any(is_hidden(*name, hidden) for name in names), hidden


def test_numpy():
    """All names in `aerosandbox.numpy` that NumPy does not have, or that differ, are shown."""
    shown = {
        name.removeprefix("numpy.").removeprefix("typing.")
        for name in get_shown_names()
        if name.startswith("numpy.")
    }
    for name in dir(np):
        obj = getattr(np, name)
        if (
            not name.startswith("_")
            and getattr(numpy, name, None) is not obj
            and not isinstance(obj, type(np))  # A module
            and getattr(obj, "__module__", "") != "typing"
            and not str(obj).startswith("typing.")
        ):
            assert name in shown


def test_units():
    for module, name in get_public_names():
        if module == "tools.units":
            assert f"`{name}`" in units.__doc__


if __name__ == "__main__":
    print(f"{len(get_shown_names())} names are in the reference. Missing:")
    print("\n".join(get_missing_names()) or "none")
