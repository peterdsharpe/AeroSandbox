"""
Checks that the API reference (in `great-docs.yml`) has every public name of AeroSandbox, and no name that does
not exist. Run it with `pytest docs/test_reference.py`, or as a script to print what is missing.

Public is what a module defines at its top level without a leading underscore, except for `NOT_SHOWN`.

The reference also marks what is experimental, in the text of its sections (`desc`): a section whose text has
`EXPERIMENTAL_SECTION` is experimental as a whole, and one whose text has `EXPERIMENTAL_PARTS`, followed by names in
backticks up to the end of the sentence, has these experimental parts. Their docstrings, and no others, have the line
`EXPERIMENTAL`; an experimental argument (as `` `Opti.variable(axes=...)` ``) has `EXPERIMENTAL_ARGUMENT` in its entry.
"""

import ast
import importlib
import inspect
import re
from pathlib import Path

import numpy
import yaml

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.tools import units

ROOT = Path(asb.__file__).parent

# Modules (with all their submodules) and names that users can import, but that are not in the reference
NOT_SHOWN = {
    # Parts of classes and functions that are in the reference
    "aerodynamics.aero_3D.aero_buildup_submodels",
    "aerodynamics.aero_3D.lifting_line.tall",
    "aerodynamics.aero_3D.lifting_line.wide",
    "aerodynamics.aero_3D.nonlinear_lifting_line.tall",
    "aerodynamics.aero_3D.nonlinear_lifting_line.wide",
    "aerodynamics.aero_3D.vortex_lattice_method.tall",
    "aerodynamics.aero_3D.vortex_lattice_method.wide",
    "geometry.airplane_readers",  # `from_AVL()` and `from_XFLR5()` of `Airplane` and `MassProperties`
    "geometry.mesh_utilities",  # `mesh_body()` and `draw()`
    "geometry.openvsp_io",  # `Airplane.export_OpenVSP_vspscript()`
    "numpy.integrate_discrete",  # `np.integrate_discrete_intervals()`, which is in `aerosandbox.numpy` itself
    "tools.inspect_tools",  # The names in the messages of `Opti`
    "tools.pretty_plots.labellines.utils",  # `labelLines()`
    "tools.pretty_plots.threedim.preset_view_angles",  # `set_preset_3d_view_angle()`, which says what names it has
    "tools.pretty_plots.utilities",  # `plot_smooth()` and `plot_with_bootstrapped_uncertainty()`
    "tools.webplotdigitizer_reader.remove_nan_rows",  # `read_webplotdigitizer_csv()`, like the next one
    "tools.webplotdigitizer_reader.string_to_float",
    # Constants within the model of a radioisotope generator
    "library.power_nuclear_rtg.c",
    "library.power_nuclear_rtg.helium_4_mass_amu",
    "library.power_nuclear_rtg.pb_206_mass_amu",
    "library.power_nuclear_rtg.po_210_half_life",
    "library.power_nuclear_rtg.po_210_mass_amu",
    # A type hint
    "library.aerodynamics.high_lift.HighLiftDevice",
    # Copies of names that are in the reference
    "atmosphere.thermodynamics.gas.universal_gas_constant",  # `gas_constant_universal`
    "numpy.calculus.asarray",  # NumPy's
    "visualization.plotly_Figure3D.reflect_over_XZ_plane",  # `asb.reflect_over_XZ_plane()`
    # Unfinished, deprecated, or for maintainers
    "common.are_known_to_be_equal",
    "common.check_options",
    "common.find_in",
    "common.get_numbers",
    "common.map_tensors",
    "common.refuse_derivatives",
    "geometry.common.fraction_between",
    "geometry.common.nonzero",
    "geometry.common.numbers_only",
    "geometry.common.square_root",
    "geometry.common.stack_attribute",
    "optimization.opti.get_opti",
    # The page of the module names its units: see `test_units()`
    "tools.units",
}
# In these modules, only the functions are public: the data at the top level belongs to the models.
ONLY_FUNCTIONS = {"library.propulsion_small_solid_rocket", "library.winds"}

# The marks of what is experimental: see above
EXPERIMENTAL = "Experimental: its names, arguments and results may change in any 5.x release."
EXPERIMENTAL_SECTION = "Experimental: their names, arguments and results may change in any 5.x release."
EXPERIMENTAL_PARTS = "Experimental, and may change in any 5.x release:"
EXPERIMENTAL_ARGUMENT = "Experimental: may change in any 5.x release."

# Experimental parts whose docstrings don't have their line yet: other branches add them. Delete each one when its
# docstring has it (the test says when). This set must be empty, and deleted, before the API of 5.0 is frozen.
NOT_YET_MARKED = {
    # optimization/
    "Opti.require",
    "Opti.named",
    "Opti.explain",
    "Opti.variable(axes=)",
    "OptiSol.requirements",
    "OptiSol.explain",
    "OptiSol.save",
    "load_records",
    # geometry/
    "Extrusion",
    "Sweep",
    "BRep",
    "FormedSheet",
    "geometry.closed_surface.ClosedSurface",
    "Airplane.closed_surface",
    "Airplane.from_OpenVSP",
    "Airplane.export_OpenVSP",
    "Airplane.export_OpenVSP_vspscript",
    # propulsion/
    "RotorNoise",
    "PropellerSlipstream",
    # manufacturing/ (its data, such as `STOCKS`, have no docstring of their own)
    *(
        f"manufacturing.{name}"
        for name in (
            "ThreeView", "WingPlan", "PartsAtScale", "SectionView", "SparSchedule", "BillOfMaterialsSheet",
            "MassTable", "Notes", "BoardPlan", "DrawingPackage", "DrawingStyle", "Sheet", "TitleBlock", "View",
            "Dimension", "HotWireCut", "HotWireMachine", "HotWireTemplate", "WingStructure", "Ribs", "JigTabs",
            "SparCap", "Layer", "Spar", "ShearWeb", "Skin", "Film", "LeadingEdge", "TrailingEdge",
            "ControlSurfaceSplit", "jigs.for_structure", "Jigs", "IncidenceGauge", "export_step", "export_stl",
            "bill_of_materials", "BillOfMaterials", "compare_mass", "check", "Finding", "Findings", "Stock",
            "nest", "StockSheet", "NestedPart", "write_svg", "write_dxf",
        )
    ),
}  # fmt: skip


def get_sections() -> list[dict]:
    """Get the sections of the reference, as in `great-docs.yml`."""
    text = (Path(__file__).parent / "great-docs.yml").read_text(encoding="utf-8")
    return yaml.safe_load(text)["reference"]["sections"]


def get_names_in(section: dict) -> list[str]:
    """Get the full names in a section of the reference, without `aerosandbox.` in front."""
    names = []

    def visit(entries: list, package: str) -> None:
        for entry in entries:
            if isinstance(entry, str):
                names.append(package + entry)
            elif "path" in entry:  # A page with several names
                visit(entry["contents"], package)
            else:
                names.append(package + entry["name"])

    package = section.get("package", "aerosandbox").removeprefix("aerosandbox")
    visit(section.get("contents", []), (package + ".").lstrip("."))
    return names


def get_shown_names() -> list[str]:
    """Get the full names in the reference, without `aerosandbox.` in front."""
    return [name for section in get_sections() for name in get_names_in(section)]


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
            or part == "conftest"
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


def test_top_level_names_are_shown_as_such():
    """What is in `asb` itself must not be in the reference under a longer name."""
    shown = get_shown_names()
    for name, obj in vars(asb).items():
        if not name.startswith("_") and getattr(obj, "__module__", "").startswith("aerosandbox"):
            assert name in shown


def test_exceptions_are_needed():
    names = get_public_names()
    for hidden in NOT_SHOWN:
        assert any(is_hidden(*name, hidden) for name in names), hidden


def test_numpy():
    """All names in `aerosandbox.numpy` that NumPy does not have, or that take more arguments, are shown."""
    shown = {
        name.removeprefix("numpy.").removeprefix("typing.")
        for name in get_shown_names()
        if name.startswith("numpy.")
    }
    for name in dir(np):
        obj = getattr(np, name)
        if (
            not name.startswith("_")
            and getattr(numpy, name, None) is not getattr(obj, "__wrapped__", obj)
            and not isinstance(obj, type(np))  # A module
            and getattr(obj, "__module__", "") != "typing"
            and not str(obj).startswith("typing.")
        ):
            assert name in shown


def test_units():
    for module, name in get_public_names():
        if module == "tools.units":
            assert f"`{name}`" in units.__doc__


def get_experimental_parts() -> dict[str, tuple[object, str, str | None]]:
    """Get what the reference marks as experimental, by name: (the object that has it, its name there, an argument).

    A name in the reference is its own object's under "". A part that a section lists, such as `Opti.require()`,
    starts with the last part of a name in the reference.
    """
    shown = get_shown_names()
    parts = {}
    for section in get_sections():
        text = " ".join(section.get("desc", "").split())
        if EXPERIMENTAL_SECTION in text:
            parts |= {name: (get_shown_object(name), "", None) for name in get_names_in(section)}
        if EXPERIMENTAL_PARTS in text:
            sentence = re.match(r"(?:`[^`]*`|[^`.])*", text.split(EXPERIMENTAL_PARTS, 1)[1])
            listed = re.findall(r"`([^`]+)`", sentence[0] if sentence else "")
            assert listed, section
            for part in listed:
                match = re.fullmatch(r"(\w+)((?:\.\w+)*)(?:\(\)|\((\w+)=\.\.\.\))?", part)
                assert match, part
                first, rest, argument = match[1], match[2], match[3]
                names = [name for name in shown if name.split(".")[-1] == first]
                assert len(names) == 1, f"{part}: not one name of the reference, but {names}"
                path = names[0] + rest
                owner, _, attribute = path.rpartition(".") if rest else (path, "", "")
                key = path + (f"({argument}=)" if argument else "")
                parts[key] = (get_shown_object(owner), attribute, argument)
    return parts


def get_docstring_text(obj: object) -> str:
    """The text of a docstring before its sections, such as "Parameters" (with that of `__init__()` for a class)."""
    docstrings = [obj.__doc__ if isinstance(obj, type) or obj.__doc__ != type(obj).__doc__ else None]
    if isinstance(obj, type) and "__init__" in vars(obj):
        docstrings.append(obj.__init__.__doc__)
    texts = []
    for docstring in docstrings:
        docstring = inspect.cleandoc(docstring or "")
        first_section = re.search(r"^\S.*\n-{3,}$", docstring, flags=re.MULTILINE)
        texts.append(docstring[: first_section.start() if first_section else None])
    return "\n".join(texts)


def is_marked(obj: object) -> bool:
    return EXPERIMENTAL in (line.strip() for line in get_docstring_text(obj).splitlines())


def get_argument_entry(function: object, argument: str) -> str:
    """The entry of an argument in the docstring of a function, as in the reference."""
    docstring = inspect.cleandoc(getattr(function, "__doc__", None) or "")
    entry = re.search(rf"^{argument}(?: :.*)?\n(?:(?:[ \t]+.*)?\n)*", docstring + "\n", flags=re.MULTILINE)
    assert entry, f"{function} has no entry for `{argument}`"
    return " ".join(entry[0].split())


def get_members(cls: type) -> list[tuple[type, str]]:
    """The methods and properties of a class of AeroSandbox and its AeroSandbox bases, as (the class, the name)."""
    return [
        (base, name)
        for base in cls.__mro__
        if base.__module__.startswith("aerosandbox")
        for name, member in vars(base).items()
        if not name.startswith("_")
        and (isinstance(member, (property, classmethod, staticmethod)) or inspect.isfunction(member))
    ]


def says_it_is_experimental(owner: object, attribute: str, argument: str | None) -> bool:
    """Whether an experimental part, from `get_experimental_parts()`, says so (data, which have no docstring, do)."""
    obj = getattr(owner, attribute) if attribute else owner
    if argument:
        return EXPERIMENTAL_ARGUMENT in get_argument_entry(obj, argument)
    return obj.__doc__ == type(obj).__doc__ and not isinstance(obj, type) or is_marked(obj)


def test_experimental_parts_say_so():
    """What the reference marks as experimental has the line `EXPERIMENTAL` in its docstring, and nothing else has it."""
    parts = get_experimental_parts()
    assert NOT_YET_MARKED <= parts.keys(), NOT_YET_MARKED - parts.keys()
    for key, part in parts.items():
        marked = says_it_is_experimental(*part)
        if key in NOT_YET_MARKED:
            assert not marked, f"{key} is marked now: remove it from NOT_YET_MARKED"
        else:
            assert marked, f"{key} is experimental: its docstring needs the line {EXPERIMENTAL!r}"

    experimental = {id(owner) for owner, attribute, argument in parts.values() if not attribute}
    experimental_members = {(id(owner), attribute) for owner, attribute, argument in parts.values() if not argument}
    for name in get_shown_names():
        obj = get_shown_object(name)
        if id(obj) in experimental:
            continue  # Its methods may have the line, too
        assert not is_marked(obj), f"{name} is not experimental in the reference, but its docstring says so"
        if isinstance(obj, type):
            for base, member in get_members(obj):
                if (id(obj), member) not in experimental_members and (id(base), member) not in experimental_members:
                    assert not is_marked(getattr(obj, member)), (
                        f"{name}.{member} is not experimental in the reference, but its docstring says so"
                    )


if __name__ == "__main__":
    print(f"{len(get_shown_names())} names are in the reference. Missing:")
    print("\n".join(get_missing_names()) or "none")
    print("Experimental, but without the line in the docstring:")
    print("\n".join(key for key, part in get_experimental_parts().items() if not says_it_is_experimental(*part)))
