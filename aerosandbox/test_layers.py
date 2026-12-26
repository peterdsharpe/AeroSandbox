"""
The layers of AeroSandbox, from the bottom: numerics, optimization, geometry, physics. A module imports, at its top, only
modules of its own layer or below; a method that needs a higher layer imports it when it is called. The numerics import no
higher layer at all: the optimization layer gives them its engine (see `aerosandbox.numpy._unsolved.load_engine`).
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
    "visualization": 0,
    "_optional_packages": 0,
    # Optimization, with the base classes of all objects, how to save them, and models for optimization
    "optimization": 1,
    "common": 1,
    "_data_format": 1,
    "modeling": 1,
    # Geometry
    "geometry": 2,
    # Physics. `import aerosandbox` itself brings all layers.
    **dict.fromkeys(
        "aerodynamics atmosphere dynamics library performance propulsion structures weights".split(),
        3,
    ),
    "": 3,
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


def _imports(path: Path, in_functions: bool):
    """Yield the line and the module of each import that runs when the module is imported, or else in a function."""

    def visit(statements):
        for node in statements:
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not in_functions
            ):
                continue
            if isinstance(node, ast.If) and ast.unparse(node.test) in (
                "TYPE_CHECKING",
                "__name__ == '__main__'",
            ):
                yield from visit(node.orelse)
                continue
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
            for field in ("body", "orelse", "handlers", "finalbody"):
                yield from visit(getattr(node, field, []))

    yield from visit(ast.parse(path.read_text(encoding="utf-8")).body)


def _get_origins() -> dict[str, str]:
    """Return the module that each name of `aerosandbox/__init__.py` comes from."""
    origins = {}
    for node in ast.parse((ROOT / "__init__.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "aerosandbox."
        ):
            origins |= {alias.asname or alias.name: node.module for alias in node.names}
    return origins


_ORIGINS = _get_origins()


def _layer(module: str) -> int:
    return LAYERS[module.split(".")[1] if "." in module else ""]


def test_imports_point_down():
    wrong = [
        f"{path.relative_to(ROOT.parent)}:{line} imports {imported}"
        for module, path in _modules()
        for line, imported in _imports(path, in_functions=_layer(module) == 0)
        if imported.partition(".")[0] == "aerosandbox"
        and _layer(imported) > _layer(module)
    ]
    assert not wrong, (
        "These imports point up (see the docstring of this file):\n"
        + "\n".join(wrong)
    )


def test_import_loads_no_optional_libraries():
    """CasADi loads with the first optimization, and NeuralFoil, PyTorch and JAX when they are used."""
    code = "import sys, aerosandbox.numpy; print(*sorted({'casadi', 'neuralfoil', 'torch', 'jax'} & set(sys.modules)))"
    loaded = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split()
    assert loaded == []


if __name__ == "__main__":
    import pytest

    pytest.main([__file__])
