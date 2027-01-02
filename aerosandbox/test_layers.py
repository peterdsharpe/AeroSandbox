"""
The layers of AeroSandbox, from the bottom: numerics, optimization, geometry, physics, manufacturing. A module imports,
at its top, only modules of its own layer or below; a method that needs a higher layer imports it when it is called. The
numerics import no higher layer at all: the optimization layer gives them its engine (see
`aerosandbox.numpy._unsolved.load_engine`).
"""

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent

LAYERS = {
    # Numerics, and the tools beside all layers, which any of them may use
    "numpy": 0,
    "tools": 0,
    "_callers": 0,
    "_files": 0,
    "_optional_packages": 0,
    "_renamed": 0,
    "_findings": 0,  # The one type of a finding, of `mfg.check()` and `asb.review()`
    "_report": 0,  # The one type of a report, of the optimization's and `asb.review()`
    # Optimization, with the base classes of all objects, how to save them, and models for optimization
    "optimization": 1,
    "common": 1,
    "_data_format": 1,
    "modeling": 1,
    # Geometry
    "geometry": 2,
    "visualization": 2,
    # Physics. `import aerosandbox` itself brings all layers.
    **dict.fromkeys(
        "aerodynamics atmosphere dynamics library performance propulsion structures weights".split(),
        3,
    ),
    "design_review": 3,  # `asb.review()`, which runs the analyses
    "": 3,
    # Manufacturing: parts, CAD, cut files and drawings of a solved airplane, which no physics imports
    "manufacturing": 4,
}


def _modules():
    """Yield the name and the path of each module of AeroSandbox, without tests and scripts."""
    for path in sorted(ROOT.rglob("*.py")):
        parts = path.relative_to(ROOT.parent).with_suffix("").parts
        packages = [ROOT.parent.joinpath(*parts[:i]) for i in range(1, len(parts))]
        if path.name.startswith("test_") or path.name == "conftest.py":
            continue
        if all((package / "__init__.py").exists() for package in packages):
            yield ".".join(parts).removesuffix(".__init__"), path


_IMPORT_FUNCTIONS = ("importlib.import_module", "import_module", "__import__")


def _imports(source: str, in_functions: bool):
    """Yield the line and the module of each import that runs when the module is imported, or else in a function."""

    def calls(node):
        """Yield the imports by `importlib.import_module("...")` or `__import__("...")` in the expressions of a statement."""
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.stmt, ast.match_case, ast.excepthandler)):
                continue  # These are visited on their own
            for call in ast.walk(child):
                if (
                    isinstance(call, ast.Call)
                    and ast.unparse(call.func) in _IMPORT_FUNCTIONS
                    and call.args
                    and isinstance(call.args[0], ast.Constant)
                    and isinstance(call.args[0].value, str)
                ):
                    yield call.lineno, call.args[0].value

    def visit(statements):
        for node in statements:
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not in_functions
            ):
                continue
            test = ast.unparse(node.test) if isinstance(node, ast.If) else ""
            if test.endswith("TYPE_CHECKING") or test == "__name__ == '__main__'":
                yield from visit(node.orelse)
                continue
            yield from calls(node)
            if isinstance(node, ast.Import):
                yield from ((node.lineno, alias.name) for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                if (
                    node.module == "aerosandbox"
                ):  # Such as `from aerosandbox import Opti`
                    yield from (
                        (
                            node.lineno,
                            _ORIGINS.get(alias.name, f"aerosandbox.{alias.name}"),
                        )
                        for alias in node.names
                    )
                else:
                    yield node.lineno, node.module
            for field in ("body", "orelse", "handlers", "finalbody", "cases"):
                yield from visit(getattr(node, field, []))

    yield from visit(ast.parse(source).body)


def _get_origins() -> dict[str, str]:
    """Return the module that each name of `aerosandbox/__init__.py` comes from."""
    origins: dict[str, str] = {}
    for node in ast.parse((ROOT / "__init__.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.startswith("aerosandbox."):
                origins |= {alias.asname or alias.name: module for alias in node.names}
    return origins


_ORIGINS = _get_origins()


def _layer(module: str) -> int:
    return LAYERS[module.split(".")[1] if "." in module else ""]


def test_imports_point_down():
    wrong = [
        f"{path.relative_to(ROOT.parent)}:{line} imports {imported}"
        for module, path in _modules()
        for line, imported in _imports(
            path.read_text(encoding="utf-8"), in_functions=_layer(module) == 0
        )
        if imported.partition(".")[0] == "aerosandbox"
        and _layer(imported) > _layer(module)
    ]
    assert not wrong, (
        "These imports point up (see the docstring of this file):\n" + "\n".join(wrong)
    )


def test_imports_are_found():
    source = """
import typing
from typing import TYPE_CHECKING
import aerosandbox.weights
if TYPE_CHECKING:
    import aerosandbox.unseen
if typing.TYPE_CHECKING:
    import aerosandbox.unseen
if __name__ == "__main__":
    import aerosandbox.unseen
match 1:
    case 1:
        import aerosandbox.geometry
importlib.import_module("aerosandbox.library")
x = [__import__("aerosandbox.dynamics")]
def f():
    import aerosandbox.in_function
    importlib.import_module("aerosandbox.in_function")
"""
    found = {module for _, module in _imports(source, in_functions=False)}
    assert {m for m in found if m.startswith("aerosandbox")} == {
        "aerosandbox.weights",
        "aerosandbox.geometry",
        "aerosandbox.library",
        "aerosandbox.dynamics",
    }
    found = {module for _, module in _imports(source, in_functions=True)}
    assert "aerosandbox.in_function" in found and "aerosandbox.unseen" not in found


def test_import_aerosandbox_loads_no_optional_libraries():
    """
    `import aerosandbox` loads no CasADi, NeuralFoil, PyTorch or JAX: CasADi loads with the first optimization, the others
    when they are used. (`import aerosandbox.numpy` runs `aerosandbox/__init__.py` first, so this holds for it, too.)
    """
    code = "import sys, aerosandbox; print(*sorted({'casadi', 'neuralfoil', 'torch', 'jax'} & set(sys.modules)))"
    loaded = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT.parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert loaded == []


if __name__ == "__main__":
    import pytest

    pytest.main([__file__])
