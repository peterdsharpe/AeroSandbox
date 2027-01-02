"""
Runs the examples (`>>>`) in all docstrings of AeroSandbox.

They run in the namespace of their module, with an `airplane` and a few other objects that many of them
take as given. So a user may need to import the function that an example is about, and to define these.
"""

import ast
import doctest
import functools
import importlib
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

_ROOT = Path(asb.__file__).parent


def _make_airplane() -> asb.Airplane:
    """Make the `airplane` that many examples take as given."""
    wing = asb.Wing(
        name="Main Wing",
        symmetric=True,
        xsecs=[
            asb.WingXSec([0, 0, 0], 0.2, airfoil=asb.Airfoil("sd7037")),
            asb.WingXSec([0.03, 1, 0.1], 0.14, airfoil=asb.Airfoil("sd7037")),
        ],
    )
    elevator = asb.ControlSurface(name="Elevator")
    tail = asb.Wing(
        name="Horizontal Stabilizer",
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                [0.8, y, 0],
                0.1,
                twist_deg=0,
                airfoil=asb.Airfoil("naca0010"),
                control_surfaces=[elevator],
            )
            for y in [0, 0.3]
        ],
    )
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec([x, 0, 0], radius=r)
            for x, r in [(-0.2, 0), (0, 0.04), (0.9, 0.01)]
        ]
    )
    return asb.Airplane(wings=[wing, tail], fuselages=[fuselage])


# Examples that do not run here, and why
SKIPPED = {
    "aerosandbox.aerodynamics.aero_2D.mses:.MSES": "Needs MSES.",
    "aerosandbox.aerodynamics.aero_2D.xfoil:.XFoil": "Needs XFoil.",
    "aerosandbox.aerodynamics.aero_3D.avl:.AVL": "Needs AVL.",
    "aerosandbox.geometry.airplane:.Airplane.from_AVL": "Needs a file from AVL.",
    "aerosandbox.geometry.airplane:.Airplane.from_XFLR5": "Needs a file from XFLR5.",
    "aerosandbox.geometry.airplane:.Airplane.from_OpenVSP": "Needs a file from OpenVSP.",
    "aerosandbox.modeling.fitting:.FittedModel.__init__": "An outline.",
    "aerosandbox.performance.mission:.Mission.payload_range": "Continues the example of `Mission`.",
    "aerosandbox.tools._pretty_plots.quickplot:.qp": "Opens a browser, and needs plotly.",
    "aerosandbox.weights.mass_properties:.MassProperties.from_AVL": "Needs a file from AVL.",
}

# Examples that take seconds with the default mesh: the class to replace, and the options that it gets
COARSER_MESHES = {
    "aerosandbox.structures.aeroelasticity:.AeroelasticAnalysis": (
        "AeroelasticAnalysis",
        {"spanwise_resolution": 4, "chordwise_resolution": 2},
    ),
}


def _find_docstrings_with_examples() -> dict[str, str]:
    docstrings = {}

    def visit(node, name: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef)):
                visit(child, f"{name}.{child.name}")
        docstring = ast.get_docstring(node) or ""
        if ">>>" in docstring:
            docstrings[name] = docstring

    for file in sorted(_ROOT.rglob("*.py")):
        parts = file.relative_to(_ROOT.parent).with_suffix("").parts
        if not any(part == "ignore" or part.startswith("test_") for part in parts):
            module_name = ".".join(parts).removesuffix(".__init__")
            visit(ast.parse(file.read_text(encoding="utf-8")), module_name + ":")
    return docstrings


DOCSTRINGS = _find_docstrings_with_examples()
assert SKIPPED.keys() <= DOCSTRINGS.keys()


def _get_examples(docstring: str) -> list[doctest.Example]:
    """
    Get the statements in a docstring, and their outputs. (`doctest` itself cannot read them, as many
    have `>>>` in front of all lines of a statement, not only in front of the first one.)
    """
    examples = []
    for indent, code, output in re.findall(
        r"^( *)((?:>>>.*\n)(?: *(?:>>>|\.\.\.).*\n)*)((?:\1(?!>>>).*\S.*\n)*)",
        docstring + "\n",
        flags=re.MULTILINE,
    ):
        lines = [line.strip()[4:] for line in code.splitlines()]
        for statement in ast.parse("\n".join(lines)).body:
            source = "\n".join(lines[statement.lineno - 1 : statement.end_lineno])
            if ".draw(" not in source:  # Would open a window or a browser
                examples.append(doctest.Example(source, want=""))
        if output:
            examples[-1].want = output
    return examples


class _OutputChecker(doctest.OutputChecker):
    """Ignores the output of statements for which the docstring gives none."""

    def check_output(self, want: str, got: str, optionflags: int) -> bool:
        return not want or super().check_output(want, got, optionflags)


@pytest.mark.parametrize("name", DOCSTRINGS)
def test_docstring_examples(name, tmp_path, monkeypatch):
    if name in SKIPPED:
        pytest.skip(SKIPPED[name])
    if "plotly" in (name + DOCSTRINGS[name]).lower():
        pytest.importorskip("plotly")
    for package in re.findall(
        r"^\s*>>>\s*(?:import|from)\s+(\w+)", DOCSTRINGS[name], re.MULTILINE
    ):
        pytest.importorskip(package)  # Such as PyTorch, which AeroSandbox does not need
    monkeypatch.chdir(tmp_path)
    if name in COARSER_MESHES:
        cls, options = COARSER_MESHES[name]
        coarser = functools.partial(getattr(asb, cls), **options)
        monkeypatch.setattr(asb, cls, coarser)

    airplane = _make_airplane()
    module = importlib.import_module(name.split(":")[0])
    test = doctest.DocTest(
        examples=_get_examples(DOCSTRINGS[name]),
        globs=vars(module)
        | {
            "__name__": "__main__",  # As in a script: classes it makes are not AeroSandbox's
            "asb": asb,
            "mfg": importlib.import_module("aerosandbox.manufacturing"),
            "np": np,
            "plt": plt,
            "airplane": airplane,
            "my_airplane": airplane,
            "wing": airplane.wings[0],
            "opti": asb.Opti(),
            "op_point": asb.OperatingPoint(velocity=20, alpha_deg=3),
            "mass_props": asb.MassProperties(
                mass=1.5, x_cg=0.06, Ixx=0.1, Iyy=0.1, Izz=0.2
            ),
        },
        name=name,
        filename=None,
        lineno=None,
        docstring=None,
    )
    runner = doctest.DocTestRunner(
        checker=_OutputChecker(),
        optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE | doctest.FAIL_FAST,
    )
    report = []
    assert test.examples
    assert runner.run(test, out=report.append).failed == 0, "".join(report)
