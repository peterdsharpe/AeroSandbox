"""
Tests for base-class and package-level behavior defined in
aerosandbox/common.py and aerosandbox/__init__.py.

These are placed here since there is no dedicated test folder for
aerosandbox/common.py; MassProperties (in this folder) is the canonical
concrete AeroSandboxObject used elsewhere to exercise base-class behavior.
"""

import ast
import functools
import inspect
import json
import pickle
import subprocess
import sys
import warnings
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox import _data_format
import casadi as cas
import dill
import pytest


class MyExplicitAnalysis(asb.ExplicitAnalysis):
    def __init__(self):
        pass


def test_get_options_returns_a_copy_of_geometry_options():
    """
    get_options() should never return the geometry object's stored options
    dict by reference; mutating the returned dict must not corrupt the
    geometry object.
    """
    wing = asb.Wing(
        name="Test Wing",
        analysis_specific_options={MyExplicitAnalysis: dict(foo=1)},
    )
    analysis = MyExplicitAnalysis()

    options = analysis.get_options(wing)
    assert options == {"foo": 1}

    options["foo"] = 999

    assert wing.analysis_specific_options[MyExplicitAnalysis]["foo"] == 1


def test_implicit_analysis_initialize_preserves_signature_and_docstring():
    """
    The @ImplicitAnalysis.initialize decorator should preserve the wrapped
    __init__'s signature and docstring (for help(), autodoc, and IDEs).
    """

    class MyImplicitAnalysis(asb.ImplicitAnalysis):
        @asb.ImplicitAnalysis.initialize
        def __init__(self, alpha: float = 5.0):
            """MyImplicitAnalysis docstring."""
            self.alpha = alpha

    parameters = inspect.signature(MyImplicitAnalysis.__init__).parameters
    assert "alpha" in parameters
    assert MyImplicitAnalysis.__init__.__doc__ == "MyImplicitAnalysis docstring."

    ### The decorator's injected behavior should be unchanged:
    analysis = MyImplicitAnalysis(alpha=2.0)
    assert analysis.alpha == 2.0
    assert analysis.opti_provided is False

    opti = asb.Opti()
    analysis = MyImplicitAnalysis(alpha=3.0, opti=opti)
    assert analysis.alpha == 3.0
    assert analysis.opti_provided is True
    assert analysis.opti is opti


def test_equality_with_arrays_in_containers():
    """
    Objects whose options contain arrays are equal if all items are equal.
    """

    def make_wing(*values):
        return asb.Wing(
            analysis_specific_options={"a": {"b": [np.array(values), 1], "c": 2}}
        )

    assert make_wing(1, 2) == make_wing(1, 2)
    assert make_wing(1, 2) != make_wing(1, 3)
    assert make_wing(1, 2) != make_wing(1, 2, 3)


def test_save_and_load(tmp_path):
    """
    Saving does not make an object unequal to its copies, and a file without metadata loads with
    a warning.
    """
    wing = asb.Wing(name="Wing")
    copy_of_wing = wing.deepcopy()
    wing.save(tmp_path / "wing.asb", verbose=False)
    assert wing == copy_of_wing
    assert asb.load(tmp_path / "wing.asb", verbose=False) == wing

    with open(tmp_path / "old.asb", "wb") as f:
        dill.dump(copy_of_wing, f)
    with pytest.warns(UserWarning, match="without metadata"):
        old = asb.load(tmp_path / "old.asb", verbose=False, allow_pickle=True)
    assert old == wing

    # Saving it again converts it to the safe format
    old.save(tmp_path / "old.asb", verbose=False)
    assert asb.load(tmp_path / "old.asb", verbose=False) == wing


def _save_and_load(x, tmp_path):
    """
    Return a copy of `x`, by way of an attribute of a Wing in a file.
    """
    wing = asb.Wing()
    wing.x = x
    wing.save(tmp_path / "x.asb", verbose=False)
    return asb.load(tmp_path / "x.asb", verbose=False).x


@pytest.mark.parametrize(
    "x",
    [
        None,
        True,
        10**30,
        0.1 + 0.2,
        -0.0,
        5e-324,
        float("inf"),
        float("nan"),
        'Ä "quoted" \n name \ud800',
        [1, 2.0, (3, [None])],
        (),
        {"a": 1, "b": {}},
        {"$tuple": [1]},
        {1: "a", (2, 3): "b", None: "c", asb.AVL: {"d": np.cosspace}},
        np.float64(1) / 3,
        np.float32(0.1),
        np.int64(3),
        np.bool_(True),
        np.str_("a"),
        np.array(0.1),
        np.array([[0.1, -0.0], [np.nan, -np.inf]]),
        np.array([0.1, 1e-45], dtype="float32"),
        np.array([2**64 - 1], dtype="uint64"),
        np.zeros((0, 3)),
        np.array([[True], [False]]),
        np.array(["a", "bcd"]),
    ],
    ids=repr,
)
def test_file_is_exact(x, tmp_path):
    """
    Values keep their types and all their digits in a file. (`repr()` shows both.)
    """
    y = _save_and_load(x, tmp_path)
    assert type(y) is type(x)
    assert repr(y) == repr(x)
    if isinstance(x, np.ndarray):
        assert y.dtype == x.dtype
        assert y.shape == x.shape
        assert y.tobytes() == x.tobytes()


def test_save_airplane_and_analysis(tmp_path):
    """
    An airplane, and an analysis with its results, are the same after loading. An airfoil that two
    cross-sections share is still one object, and the file is text.
    """
    airfoil = asb.Airfoil("naca2412")
    airplane = asb.Airplane(
        name="Plane",
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, y, 0],
                        airfoil=airfoil,
                        control_surfaces=[asb.ControlSurface(deflection=5)],
                    )
                    for y in (0, 3)
                ],
                analysis_specific_options={
                    asb.VortexLatticeMethod: {"spanwise_spacing_function": np.sinspace}
                },
            )
        ],
        fuselages=[
            asb.Fuselage(
                xsecs=[asb.FuselageXSec(xyz_c=[x, 0, 0], radius=x) for x in (0, 1)]
            )
        ],
    )
    vlm = asb.VortexLatticeMethod(
        airplane,
        asb.OperatingPoint(velocity=10, alpha=5),
        spanwise_resolution=2,
        chordwise_resolution=2,
    )
    results = vlm.run()
    vlm.save(tmp_path / "vlm.asb", verbose=False)
    loaded = asb.load(tmp_path / "vlm.asb", verbose=False)

    assert loaded == vlm
    assert loaded.airplane == airplane
    xsecs = loaded.airplane.wings[0].xsecs
    assert xsecs[0].airfoil is xsecs[1].airfoil
    assert loaded.run()["CL"] == results["CL"]
    assert '"name": "Plane"' in (tmp_path / "vlm.asb").read_text()


def test_save_interpolated_model(tmp_path):
    model = asb.InterpolatedModel(
        {"a": np.linspace(0, 1, 4), "b": np.linspace(0, 1, 5)},
        np.arange(20.0).reshape(4, 5) ** 2,
    )
    model.save(tmp_path / "model.asb", verbose=False)
    loaded = asb.load(tmp_path / "model.asb", verbose=False)
    x = {"a": 0.4, "b": 0.7}
    assert loaded(x) == model(x)


def test_load_in_new_session(tmp_path):
    """
    An analysis that `import aerosandbox` does not import can be loaded in a new session of Python.
    """
    from aerosandbox.structures.tube_spar_bending import TubeSparBendingStructure

    spar = TubeSparBendingStructure(
        length=1,
        diameter_function=0.1,
        wall_thickness_function=0.01,
        bending_distributed_force_function=1.0,
        points_per_point_load=5,
    )
    spar.save(tmp_path / "spar.asb", verbose=False)
    code = (
        "import sys, aerosandbox as asb; "
        "spar = asb.load(sys.argv[1], verbose=False); "
        "print(type(spar).__name__, repr(spar.u.tolist()))"
    )
    output = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "spar.asb")],
        cwd=Path(asb.__file__).parents[1],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert output.strip() == f"TubeSparBendingStructure {spar.u.tolist()!r}"


# Public classes that are not AeroSandbox objects, so an object that has one as an attribute cannot be
# saved as data. Only list tools here. A class that holds a design or results, such as those of an
# analysis, should inherit from `asb.AeroSandboxObject` instead.
_NOT_OBJECTS = {
    "BlackBox",
    "Figure3D",
    "GFG",
    "ImplicitAnalysis.ImplicitAnalysisInitError",
    "LogAutoMinorLocator",
    "NaturalUnivariateSpline",
    "Opti",
    "OptiSol",
    "OptimizationState",
    "Timer",
    "WingStructureGenerator",
    "WingWake",
    "XFoil.XFoilError",
    # `LinearPotentialFlow` is not ready for use
    "LinearPotentialFlow.Elements",
    "LinearPotentialFlow.FuselagePrescribedSourceLineElements",
    "LinearPotentialFlow.PanelElements",
    "LinearPotentialFlow.WingHorseshoeVortexElements",
    "LinearPotentialFlow.WingLiftingLineElements",
}


def test_all_classes_are_known():
    """
    Each public class in the source code of AeroSandbox is either known to `_data_format`, or listed in
    `_NOT_OBJECTS`. If this fails for a new class of AeroSandbox objects, `import aerosandbox` does not
    import its module: add that to `_data_format._OTHER_MODULES`.
    """
    names = []

    def find_classes(node, prefix=""):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                names.append(prefix + child.name)
                find_classes(child, prefix=f"{prefix}{child.name}.")
            else:
                find_classes(child)

    for file in Path(asb.__file__).parent.rglob("*.py"):
        if not file.name.startswith("test_"):
            find_classes(ast.parse(file.read_text(encoding="utf-8")))

    assert len(names) == len(set(names)), "Files identify classes by these names."
    known = set(_data_format._get_classes())
    public = {name for name in names if not name.startswith("_")}
    assert {name for name in known if not name.startswith("_")} == public - _NOT_OBJECTS


def _make_airplane():
    airfoil = asb.Airfoil("naca2412")
    return asb.Airplane(
        name="Plane",
        wings=[
            asb.Wing(
                name="Wing",
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[0, y, 0], chord=0.2, airfoil=airfoil)
                    for y in (0, 1)
                ],
            ),
            asb.Wing(
                name="Tail",
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0.9, y, 0.1],
                        chord=0.15,
                        airfoil=asb.KulfanAirfoil("naca0010"),
                        control_surfaces=[asb.ControlSurface(name="Elevator")],
                    )
                    for y in (0, 0.3)
                ],
                analysis_specific_options={asb.AVL: {"component": 2}},
            ),
        ],
        fuselages=[
            asb.Fuselage(
                xsecs=[
                    asb.FuselageXSec(xyz_c=[x, 0, 0], radius=r)
                    for x, r in ((-0.3, 0), (0, 0.05), (0.9, 0.02))
                ]
            )
        ],
        propulsors=[asb.Propulsor(xyz_c=[-0.3, 0, 0], radius=0.1)],
    )


def _make_propeller():
    airfoil = asb.Airfoil("naca4412")
    return asb.Propeller(
        xsecs=[
            asb.PropellerXSec(radius=r, chord=0.02, twist=t, airfoil=airfoil)
            for r, t in ((0.02, 40), (0.12, 10))
        ]
    )


def _run_propeller():
    analysis = asb.BladeElementMomentum(
        _make_propeller(),
        asb.OperatingPoint(velocity=np.linspace(0, 12, 3)),
        rpm=6000,
        radial_resolution=5,
    )
    analysis.results = analysis.run()
    return analysis


def _run(analysis_class, op_point=None, **kwargs):
    """
    Return an analysis that has its own results as an attribute.
    """
    if op_point is None:
        op_point = asb.OperatingPoint(velocity=12, alpha=4)
    analysis = analysis_class(_make_airplane(), op_point, **kwargs)
    analysis.results = analysis.run()
    return analysis


def _trim(**kwargs):
    return asb.Trim(
        _make_airplane(),
        asb.OperatingPoint(velocity=12),
        asb.MassProperties(mass=1, x_cg=0.06),
        controls=["Elevator"],
        **kwargs,
    )


def _solve_dynamics(cls):
    """
    Return the solution of an optimization problem that contains dynamics.
    """
    opti = asb.Opti()
    state = {
        k: opti.variable(init_guess=np.ones(3))
        for k in cls(asb.MassProperties(mass=2)).state
    }
    dynamics = cls(mass_props=asb.MassProperties(mass=2), **state)
    opti.minimize(sum(np.sum((x - np.arange(3)) ** 2) for x in state.values()))
    return opti.solve(verbose=False)(dynamics)


def _get_class(name):
    return _data_format._get_classes()[name]


# For each public class of AeroSandbox objects, a function that makes one: solved, if it is an analysis.
_EXAMPLES = {
    "AeroBuildup": lambda: _run(asb.AeroBuildup),
    "AeroBuildup.AeroComponentResults": lambda: _run(
        asb.AeroBuildup, asb.OperatingPoint(velocity=12, alpha=np.linspace(0, 5, 3))
    ).results["wing_aero_components"][0],
    "Airfoil": lambda: asb.Airfoil("sd7037"),
    "AirfoilInviscid": lambda: asb.AirfoilInviscid(
        asb.Airfoil("naca2412").repanel(20), asb.OperatingPoint(velocity=1, alpha=3)
    ),
    "Airplane": _make_airplane,
    "Atmosphere": lambda: asb.Atmosphere(altitude=np.linspace(0, 1e4, 3)),
    "BladeElementMomentum": _run_propeller,
    "ControlSurface": lambda: asb.ControlSurface(deflection=5),
    **{
        name: functools.partial(_solve_dynamics, getattr(asb, name))
        for name in vars(asb)
        if name.startswith("Dynamics")
    },
    "Fuselage": lambda: _make_airplane().fuselages[0],
    "FuselageXSec": lambda: asb.FuselageXSec(width=1, height=2),
    "IBL2": lambda: _get_class("IBL2")(np.ones(3), np.ones(3), 1e-5, 1e-3),
    "InterpolatedModel": lambda: asb.InterpolatedModel(
        {"a": np.linspace(0, 1, 4), "b": np.linspace(0, 1, 5)}, np.ones((4, 5))
    ),
    "KulfanAirfoil": lambda: asb.KulfanAirfoil("sd7037"),
    "LiftingLine": lambda: _run(asb.LiftingLine),
    "LiftingLine.AeroComponentResults": lambda: asb.LiftingLine(
        _make_airplane(), asb.OperatingPoint(velocity=12, alpha=4)
    ).wing_aerodynamics(),
    "MassProperties": lambda: asb.mass_properties_of_sphere(mass=3, radius=1),
    "NonlinearLiftingLine": lambda: _run(
        asb.NonlinearLiftingLine, spanwise_resolution=2
    ),
    "OperatingPoint": lambda: asb.OperatingPoint(velocity=np.linspace(1, 2, 3)),
    "PerfectGas": lambda: _get_class("PerfectGas")().process(
        "isentropic", new_pressure=2e5
    ),
    "Polygon": lambda: _get_class("Polygon")([[0, 0], [1, 0], [0, 1]]),
    "Propeller": _make_propeller,
    "PropellerXSec": lambda: _make_propeller().xsecs[0],
    "Propulsor": lambda: asb.Propulsor(radius=2),
    "TransverseGustPitchControl": lambda: _get_class("TransverseGustPitchControl")(
        reduced_time=np.linspace(0, 10, 20), gust_profile=np.ones(20), velocity=1
    ),
    "Trim": _trim,
    "TubeSparBendingStructure": lambda: _get_class("TubeSparBendingStructure")(
        length=1,
        diameter_function=0.1,
        wall_thickness_function=0.01,
        bending_distributed_force_function=1.0,
        bending_point_forces={0.5: 1.0},
        points_per_point_load=5,
    ),
    "UnstructuredInterpolatedModel": lambda: asb.UnstructuredInterpolatedModel(
        np.arange(5.0), np.arange(5.0) ** 2
    ),
    "VortexLatticeMethod": lambda: _run(
        asb.VortexLatticeMethod, spanwise_resolution=2, chordwise_resolution=2
    ),
    "Wing": lambda: _make_airplane().wings[1],
    "WingXSec": lambda: asb.WingXSec(airfoil=asb.Airfoil("naca0012")),
}

# Classes whose objects cannot be saved as data, and why
_NOT_DATA = {
    "AVL": "runs another program",
    "MSES": "runs another program",
    "XFoil": "runs another program",
    "FittedModel": "contains a function",
    "LinearPotentialFlow": "is not ready for use",
}


def test_all_classes_have_an_example():
    """
    If this fails for a new class, add an example of it to `_EXAMPLES`, so that saving it is tested.
    """
    names = {
        name
        for name, cls in _data_format._get_classes().items()
        if not name.startswith("_") and not inspect.isabstract(cls)
    }
    assert names == _EXAMPLES.keys() | _NOT_DATA.keys()


@pytest.mark.parametrize("name", _EXAMPLES)
def test_save_every_class(name, tmp_path):
    """
    An object of each class can be saved and loaded, and saving the loaded object gives the same
    file. (This also compares NaN, which `==` does not.)
    """
    x = _EXAMPLES[name]()
    assert type(x).__qualname__ == name
    x.save(tmp_path / "x.asb", verbose=False)
    y = asb.load(tmp_path / "x.asb", verbose=False)
    assert type(y) is type(x)
    y.save(tmp_path / "y.asb", verbose=False)
    assert (tmp_path / "x.asb").read_text() == (tmp_path / "y.asb").read_text()

    if isinstance(x, asb.ImplicitAnalysis):  # The optimization environment is not saved
        for key in ("_opti", "sol"):
            x.__dict__.pop(key, None)
            y.__dict__.pop(key, None)
    if not isinstance(x, asb.InterpolatedModel):  # Its `fill_value` is NaN
        assert x == y


@pytest.mark.parametrize(
    "analysis",
    [
        asb.AeroBuildup,
        asb.LiftingLine,
        functools.partial(
            asb.VortexLatticeMethod,
            spanwise_resolution=2,
            chordwise_spacing_function=np.linspace,
        ),
    ],
    ids=["AeroBuildup", "LiftingLine", "VortexLatticeMethod with options"],
)
def test_save_trim(analysis, tmp_path):
    """
    A trim can be saved, also as an attribute of an airplane, and can still be used after loading.
    """
    airplane = _make_airplane()
    airplane.trim = trim = _trim(analysis=analysis)
    airplane.save(tmp_path / "airplane.asb", verbose=False)
    loaded = asb.load(tmp_path / "airplane.asb", verbose=False).trim

    assert loaded.static_margin == trim.static_margin
    if isinstance(analysis, functools.partial):
        assert loaded.analysis.func is analysis.func
        assert loaded.analysis.args == analysis.args
        assert loaded.analysis.keywords == analysis.keywords
    else:
        assert loaded.analysis is analysis

    for x in (loaded, trim):  # Compare everything else
        del x._opti, x.analysis
    assert loaded == trim


def test_save_results_in_airplane(tmp_path):
    """
    An airplane can carry the results of several analyses, whose components keep their own class.
    """
    airplane = _make_airplane()
    op_point = asb.OperatingPoint(velocity=12, alpha=4)
    airplane.buildup = asb.AeroBuildup(airplane, op_point).run()
    airplane.lifting_line = asb.LiftingLine(airplane, op_point).run()
    airplane.save(tmp_path / "airplane.asb", verbose=False)
    loaded = asb.load(tmp_path / "airplane.asb", verbose=False)
    assert loaded == airplane
    for component, cls in [
        (loaded.buildup["wing_aero_components"][0], asb.AeroBuildup),
        (loaded.lifting_line["wing_aero"], asb.LiftingLine),
    ]:
        assert type(component) is cls.AeroComponentResults
        assert component.L > 0


def test_text_format(tmp_path):
    """
    Short lists are on one line, and long ones have one item per line, so that files are easy to
    read and to compare.
    """
    x = {"a": [1, 2.5], "b": [["é, [", None, True]] * 9, "c": list(range(99)), "d": []}
    text = _data_format._to_text(x)
    assert json.loads(text) == x
    lines = text.splitlines()
    assert lines[1] == ' "a": [1, 2.5],'
    assert lines[3] == '  ["\\u00e9, [", null, true],'
    assert lines[-5:] == ["  97,", "  98", " ],", ' "d": []', "}"]


def test_save_object_that_contains_itself(tmp_path):
    wing = asb.Wing()
    wing.xsecs = [asb.WingXSec()]
    wing.xsecs[0].wing = wing
    wing.save(tmp_path / "wing.asb", verbose=False)
    loaded = asb.load(tmp_path / "wing.asb", verbose=False)
    assert loaded.xsecs[0].wing is loaded


def test_format_version_1_can_be_read(tmp_path):
    """
    Files in format version 1, which AeroSandbox 4.3.0 introduced, must stay readable in all later
    versions. Do not change this file. If a new version changes the format, add a new test.
    """
    file = tmp_path / "v1.asb"
    file.write_text(
        """{
 "format": "AeroSandbox",
 "format_version": 1,
 "asb_version": "4.3.0",
 "python_version": "3.12.13",
 "object": {
  "$object": "Wing",
  "name": "Main Wing",
  "xsecs": [
   {
    "$object": "WingXSec",
    "xyz_le": {"$array": [0.0, 0.5, 0.0], "dtype": "float64", "shape": [3]},
    "chord": {"$scalar": 0.25, "dtype": "float64"},
    "airfoil": {"$object": "KulfanAirfoil", "name": "af", "TE_thickness": 0.0, "$id": 1},
    "tip_airfoil": {"$ref": 1}
   }
  ],
  "color": {"$tuple": [1, 0, 0]},
  "fill_value": NaN,
  "analysis_specific_options": {
   "$dict": [
    [{"$class": "AVL"}, {"component": 1}],
    [{"$class": "VortexLatticeMethod"}, {"spanwise_spacing_function": {"$function": "cosspace"}}]
   ]
  }
 }
}
"""
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # The version of AeroSandbox differs
        wing = asb.load(file, verbose=False)
    assert type(wing) is asb.Wing
    assert wing.name == "Main Wing"
    xsec = wing.xsecs[0]
    assert type(xsec) is asb.WingXSec
    assert xsec.xyz_le.tolist() == [0, 0.5, 0]
    assert type(xsec.chord) is np.float64 and xsec.chord == 0.25
    assert type(xsec.airfoil) is asb.KulfanAirfoil
    assert xsec.tip_airfoil is xsec.airfoil
    assert wing.color == (1, 0, 0)
    assert np.isnan(wing.fill_value)
    assert wing.analysis_specific_options == {
        asb.AVL: {"component": 1},
        asb.VortexLatticeMethod: {"spanwise_spacing_function": np.cosspace},
    }


class _Gadget:
    """
    A pickle of this creates a file when it is loaded, as in https://github.com/peterdsharpe/AeroSandbox/issues/199
    """

    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return open, (str(self.path), "w")


@pytest.mark.parametrize("protocol", range(6))
def test_load_refuses_files_that_can_run_code(tmp_path, protocol):
    (tmp_path / "evil.asb").write_bytes(
        pickle.dumps(_Gadget(tmp_path / "proof"), protocol=protocol)
    )
    with pytest.raises(ValueError, match="can run any code"):
        asb.load(tmp_path / "evil.asb")
    assert not (tmp_path / "proof").exists()


@pytest.mark.parametrize(
    "text",
    [
        '{"$object": "Popen", "args": "touch proof"}',
        '{"$object": "subprocess.Popen"}',
        '{"$object": "AeroSandboxObject"}',  # Abstract
        '{"$object": "MyExplicitAnalysis"}',  # Not from the package
        '{"$object": "aerosandbox.numpy"}',
        '{"$object": ["Wing"]}',
        # These would run a program that the file names
        '{"$object": "AVL", "avl_command": "touch"}',
        '{"$object": "Airplane", "wings": [{"$object": "XFoil", "xfoil_command": "touch"}]}',
        '{"$object": "MSES", "mses_command": "touch"}',
        # Only spacing functions, and classes that run no program
        '{"$object": "FittedModel", "model": {"$function": "eval"}}',
        '{"$object": "FittedModel", "model": {"$function": "fromfile"}}',
        '{"$object": "FittedModel", "model": {"$class": "AVL"}}',
        '{"$object": "Wing", "x": {"$dict": [[{"$class": "Popen"}, 1]]}}',
        '{"$object": "Trim", "analysis": {"$class": "subprocess.Popen"}}',
        (
            '{"$object": "Trim", "analysis": {"$partial": {"$class": "AVL"}, "args": [], '
            '"keywords": {"avl_command": "touch"}}}'
        ),
        # Options only for analyses. This airfoil would run XFoil
        (
            '{"$object": "Trim", "analysis": {"$partial": {"$class": "Airfoil"}, "args": [], '
            '"keywords": {"generate_polars": true}}}'
        ),
        (
            '{"$object": "Trim", "analysis": {"$partial": {"$function": "cosspace"}, "args": [], '
            '"keywords": {}}}'
        ),
        # Damaged files
        '{"$object": "Wing"}',
        '{"$object": "Wing", "x": {"$array": [0], "dtype": "object", "shape": [1]}}',
        '{"$object": "Wing", "x": {"$array": [0], "dtype": "float64", "shape": [2]}}',
        '{"$object": "Wing", "x": {"$scalar": "abc", "dtype": "float64"}}',
        '{"$object": "Wing", "x": {"$tuple": [1], "extra": 1}}',
        '{"$object": "Wing", "x": {"$unknown": 1}}',
        '{"$object": "Wing", "x": {"$ref": 1}}',
        '{"$object": "Wing", "$unknown": 1}',
        '{"$function": "cosspace"}',
        "[" * 100_000 + "]" * 100_000,
        "{}",
        "1, 2",
    ],
    ids=lambda text: text[:80],
)
def test_load_refuses_malicious_and_damaged_data(tmp_path, text):
    file = tmp_path / "evil.asb"
    file.write_text(
        f'{{"format": "AeroSandbox", "format_version": 1, "object": {text}}}'
    )
    _data_format._get_classes()  # Imports the modules in its own fixed list
    modules = set(sys.modules)
    with pytest.raises(ValueError, match="evil.asb"):
        asb.load(file)
    assert set(sys.modules) == modules


def test_load_does_not_run_methods(tmp_path, monkeypatch):
    """
    Loading calls no constructor and no property setter, and attributes in a file cannot replace
    special methods.
    """

    def fail(*args, **kwargs):
        raise AssertionError("Loading a file ran a method.")

    monkeypatch.setattr(asb.KulfanAirfoil, "__init__", fail)
    monkeypatch.setattr(asb.KulfanAirfoil, "coordinates", property(fail, fail))
    file = tmp_path / "airfoil.asb"
    file.write_text(
        '{"format": "AeroSandbox", "format_version": 1, "object": '
        '{"$object": "KulfanAirfoil", "name": "a", "coordinates": 1, "__class__": 2, "__dict__": 3, '
        '"__eq__": 4}}'
    )
    with pytest.warns(UserWarning, match="AeroSandbox None"):
        airfoil = asb.load(file, verbose=False)
    assert type(airfoil) is asb.KulfanAirfoil
    assert airfoil == airfoil.copy()


def test_analyses_that_run_programs_are_not_data():
    """
    The list of these analyses is complete, so a file cannot name a program that an analysis then runs.
    """
    for name, cls in _data_format._get_classes().items():
        if name not in _data_format._CLASSES_THAT_RUN_PROGRAMS:
            source = inspect.getsource(sys.modules[cls.__module__])
            assert "subprocess" not in source and "os.system" not in source, name


def test_load_file_from_newer_version(tmp_path):
    file = tmp_path / "new.asb"
    file.write_text(
        '{"format": "AeroSandbox", "format_version": 2, "asb_version": "9.0.0", "object": {"$new": 1}}'
    )
    with pytest.raises(ValueError, match="AeroSandbox 9.0.0.*Update AeroSandbox"):
        asb.load(file)


def test_save_what_is_not_data(tmp_path):
    """
    Saving something that is not data raises an error that names the attribute, and keeps the file
    that was there. `allow_pickle=True` saves it anyway.
    """
    file = tmp_path / "wing.asb"
    wing = asb.Wing(xsecs=[asb.WingXSec(airfoil=asb.Airfoil("naca0012"))])
    wing.save(file, verbose=False)
    before = file.read_bytes()

    wing.xsecs[0].airfoil.CL_function = lambda alpha: 2 * alpha
    with pytest.raises(
        TypeError,
        match=r"`Wing\.xsecs\[0\]\.airfoil\.CL_function` is a function(.|\n)*allow_pickle=True",
    ):
        wing.save(file, verbose=False)
    assert file.read_bytes() == before

    wing.save(file, verbose=False, allow_pickle=True)
    with pytest.raises(ValueError, match="allow_pickle=True"):
        asb.load(file)
    loaded = asb.load(file, verbose=False, allow_pickle=True)
    assert loaded.xsecs[0].airfoil.CL_function(3) == 6

    with pytest.raises(TypeError, match="`MyExplicitAnalysis`, which is not one of"):
        MyExplicitAnalysis().save(file)
    with pytest.raises(TypeError, match="runs another program"):
        asb.XFoil(asb.Airfoil("naca0012")).save(file)
    with pytest.raises(TypeError, match=r"`Wing\.x\['a'\]` has the NumPy data type"):
        _save_and_load({"a": np.array([None])}, tmp_path)


def test_save_optimization_variables(tmp_path):
    """
    An object with optimization variables cannot be saved as data, but its solution can.
    """
    opti = asb.Opti()
    wing = asb.Wing(xsecs=[asb.WingXSec(chord=opti.variable(init_guess=1))])
    opti.minimize((wing.xsecs[0].chord - 2) ** 2)
    with pytest.raises(ValueError, match=r"`Wing\.xsecs\[0\]\.chord` is a CasADi"):
        wing.save(tmp_path / "wing.asb")

    # CasADi has its own way to pickle them
    with cas.global_pickle_context():
        wing.save(tmp_path / "wing.asb", verbose=False, allow_pickle=True)
    with cas.global_unpickle_context():
        symbolic = asb.load(tmp_path / "wing.asb", verbose=False, allow_pickle=True)
    assert isinstance(symbolic.xsecs[0].chord, cas.MX)

    solved = opti.solve(verbose=False)(wing)
    solved.save(tmp_path / "wing.asb", verbose=False)
    assert asb.load(tmp_path / "wing.asb", verbose=False) == solved


def test_save_implicit_analysis(tmp_path):
    """
    A solved ImplicitAnalysis can be saved, and keeps its results. It can still be used.
    """
    analysis = asb.AirfoilInviscid(
        asb.Airfoil("naca2412").repanel(20), asb.OperatingPoint(velocity=1, alpha=3)
    )
    opti = analysis.opti
    analysis.save(tmp_path / "analysis.asb", verbose=False)
    assert analysis.opti is opti

    loaded = asb.load(tmp_path / "analysis.asb", verbose=False)
    assert loaded.Cl == analysis.Cl
    assert loaded.airfoils == analysis.airfoils
    assert isinstance(loaded.opti, asb.Opti)


def test_substitute_solution_deprecation_warning_points_at_caller():
    """
    substitute_solution's DeprecationWarning should carry stacklevel=2, so
    that it is attributed to the calling code (this file), not to
    aerosandbox/common.py.
    """
    mp = asb.MassProperties(mass=1.0)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        mp.substitute_solution(sol=None)

    deprecations = [wi for wi in w if issubclass(wi.category, DeprecationWarning)]
    assert len(deprecations) == 1
    assert deprecations[0].filename == __file__


def test_docs_opens_hosted_documentation(monkeypatch):
    """
    asb.docs() should open the hosted documentation site (the Homepage
    declared in pyproject.toml), not the GitHub source tree.
    """
    import webbrowser

    opened_urls = []
    monkeypatch.setattr(webbrowser, "open_new", opened_urls.append)

    asb.docs()

    assert opened_urls == ["https://peterdsharpe.github.io/AeroSandbox/"]


if __name__ == "__main__":
    pytest.main([__file__])
