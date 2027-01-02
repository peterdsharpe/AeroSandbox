"""
Tests for base-class and package-level behavior defined in
aerosandbox/common.py and aerosandbox/__init__.py.

These are placed here since there is no dedicated test folder for
aerosandbox/common.py; MassProperties (in this folder) is the canonical
concrete AeroSandboxObject used elsewhere to exercise base-class behavior.
"""

import ast
import contextlib
import copy
import functools
import inspect
import json
import pickle
import random
import re
import subprocess
import sys
import types
import warnings
from pathlib import Path
from typing import Any

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox import _data_format, common
import casadi as cas
import dill
import pytest


class MyExplicitAnalysis(asb.ExplicitAnalysis):
    def __init__(self):
        pass


def test_objects_store_numbers_of_casadi_as_numpy():
    """
    With CasADi 3.8, NumPy's functions convert a `cas.DM` to an array with one column, which breaks calculations with 1D
    arrays. So objects store it as a float or a 1D array.
    """
    op_point = asb.OperatingPoint(velocity=cas.DM(40), alpha_deg=cas.DM([1, 2, 3]))
    assert isinstance(op_point.velocity, float)
    assert op_point.alpha_deg.tolist() == [1, 2, 3]

    airfoil = asb.Airfoil("naca2412")
    CL = airfoil.get_aero_from_neuralfoil(alpha_deg=op_point.alpha_deg, Re=1e6)["CL"]
    aero = airfoil.get_aero_from_neuralfoil(alpha_deg=cas.DM([1, 2, 3]), Re=cas.DM(1e6))
    assert aero["CL"].tolist() == CL.tolist()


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


def test_get_options_combines_defaults_and_those_of_the_object():
    """An option that the analysis does not know is an error, but not one for another analysis."""

    class MyAnalysis(asb.ExplicitAnalysis):
        default_analysis_specific_options = {asb.Wing: {"n": 1, "spacing": "cosine"}}

        def __init__(self):
            pass

    def get_options(options):
        wing = asb.Wing(analysis_specific_options={MyAnalysis: options})
        return MyAnalysis().get_options(wing)

    assert MyAnalysis().get_options(asb.Wing()) == {"n": 1, "spacing": "cosine"}
    assert get_options({"n": 5}) == {"n": 5, "spacing": "cosine"}
    with pytest.raises(TypeError, match="'spacig'.* for Wing: n, spacing"):
        get_options({"spacig": 2})

    # A subclass of an analysis gets the options for the analysis, unless the object has its own for the subclass
    class MySubclass(MyAnalysis):
        pass

    wing = asb.Wing(analysis_specific_options={MyAnalysis: {"n": 5}})
    assert MySubclass().get_options(wing) == {"n": 5, "spacing": "cosine"}
    wing.analysis_specific_options[MySubclass] = {"n": 7}
    assert MySubclass().get_options(wing) == {"n": 7, "spacing": "cosine"}
    assert MyAnalysis().get_options(wing) == {"n": 5, "spacing": "cosine"}

    options: dict[type | str, dict[str, Any]] = {
        asb.AVL: {"spanwise_resolution": 5},
        MyAnalysis: {"n": 5},
    }
    wing = asb.Wing(
        analysis_specific_options=options,
        xsecs=[
            asb.WingXSec([0, y, 0], airfoil=asb.Airfoil("naca0012")) for y in (0, 1)
        ],
    )
    airplane = asb.Airplane(wings=[wing])
    op_point = asb.OperatingPoint(velocity=10)
    asb.AeroBuildup(airplane, op_point).run()
    airplane.analysis_specific_options[asb.AeroBuildup] = {"foo": 1}
    with pytest.raises(TypeError, match="Airplane .*'foo'.* for Fuselage: E_wave_drag"):
        asb.AeroBuildup(airplane, op_point).run()
    options[asb.VortexLatticeMethod] = {"spanwise_resolution": 5}
    with pytest.raises(TypeError, match="Wing .* are none"):
        asb.VortexLatticeMethod(airplane, op_point).run()


def test_implicit_analysis_initialize_preserves_signature_and_docstring():
    """
    The @ImplicitAnalysis.initialize decorator should preserve the wrapped
    __init__'s signature and docstring (for help(), autodoc, and IDEs).
    """

    class MyImplicitAnalysis(asb.ImplicitAnalysis):
        @asb.ImplicitAnalysis.initialize
        def __init__(self, alpha: float = 5.0):
            """MyImplicitAnalysis docstring."""
            self.alpha_deg = alpha

    parameters = inspect.signature(MyImplicitAnalysis.__init__).parameters
    assert "alpha" in parameters
    assert MyImplicitAnalysis.__init__.__doc__ == "MyImplicitAnalysis docstring."

    ### The decorator's injected behavior should be unchanged:
    analysis = MyImplicitAnalysis(alpha=2.0)
    assert analysis.alpha_deg == 2.0
    assert analysis.opti_provided is False

    opti = asb.Opti()
    analysis = MyImplicitAnalysis(alpha=3.0, opti=opti)
    assert analysis.alpha_deg == 3.0
    assert analysis.opti_provided is True
    assert analysis.opti is opti

    class Undecorated(asb.ImplicitAnalysis):
        def __init__(self):
            pass

    for name in ("opti", "opti_provided"):
        with pytest.raises(
            asb.ImplicitAnalysis.ImplicitAnalysisInitError, match="initialize"
        ):
            getattr(Undecorated(), name)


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
    # NaN is the same value in a copy, but not the same as a number
    assert make_wing(1, np.nan) == make_wing(1, np.nan) and make_wing(1, np.nan) != make_wing(1, 2)
    op_point = asb.OperatingPoint(velocity=np.nan)
    assert op_point.copy() == op_point and op_point != asb.OperatingPoint(velocity=1.0)


def test_save_and_load(tmp_path):
    """
    Saving does not make an object unequal to its copies, and a file without metadata loads with
    a warning.
    """
    wing = asb.Wing(name="Wing")
    copy_of_wing = wing.copy()
    wing.save(tmp_path / "wing.asb", verbose=False)
    assert wing == copy_of_wing
    loaded = asb.load(tmp_path / "wing.asb", verbose=False)
    assert loaded == wing
    # Its metadata are not in its tree
    from aerosandbox import common

    (leaves, (_, layout)), (fresh_leaves, (_, fresh_layout)) = map(common._to_tree, (loaded, copy_of_wing))
    assert layout.keys == fresh_layout.keys and len(leaves) == len(fresh_leaves)

    with open(tmp_path / "old.asb", "wb") as f:
        dill.dump(copy_of_wing, f)
    with pytest.warns(UserWarning, match="without metadata"):
        old = asb.load(tmp_path / "old.asb", verbose=False, allow_pickle=True)
    assert old == wing

    # Saving it again converts it to the safe format
    old.save(tmp_path / "old.asb", verbose=False)
    assert asb.load(tmp_path / "old.asb", verbose=False) == wing

    # What allows code to run is named in each call: the 4.6 calls by position raise an error that names it
    with pytest.raises(TypeError, match="give `allow_pickle` by name"):
        asb.load(tmp_path / "old.asb", False, True)  # ty: ignore[too-many-positional-arguments]  # On purpose
    with pytest.raises(TypeError, match="give `allow_pickle` by name"):
        wing.save(tmp_path / "wing.asb", False, True, True)  # ty: ignore[too-many-positional-arguments]  # On purpose

    # A list where the name belongs, as in `asb.Wing([xsec])`, gave a wing without cross-sections
    with pytest.raises(TypeError, match="the first argument is `name`, a `str`, not of type `list`.*`xsecs=...`"):
        asb.Wing([asb.WingXSec()])  # ty: ignore[invalid-argument-type]  # On purpose
    for not_a_name in (asb.WingXSec(), np.array(["a", "b"])):
        with pytest.raises(TypeError, match="the first argument is `name`"):
            asb.Wing(not_a_name)  # ty: ignore[invalid-argument-type]  # On purpose
    # What can be a name stays one, as in 4.6
    for name in (1, ("a", "b"), np.array("wing")):
        asb.Wing(name)  # ty: ignore[invalid-argument-type]  # On purpose


def test_default_file_names(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    asb.Wing(name="Main Wing").save()
    asb.Wing(name="Wing v1.2").save(verbose=False)
    asb.OperatingPoint(velocity=3).save(verbose=False)
    asb.Wing().save("other.txt", verbose=False)
    asb.Wing().save("plain", automatically_add_extension=False, verbose=False)
    assert {file.name for file in tmp_path.iterdir()} == {
        "Main Wing.asb",
        "Wing v1.2.asb",
        "untitled.asb",
        "other.txt",
        "plain",
    }
    assert "Main Wing.asb" in capsys.readouterr().out
    assert asb.load("Main Wing.asb").name == "Main Wing"
    assert "Loaded Wing" in capsys.readouterr().out


def test_load_warns_about_other_versions(tmp_path):
    """Files with pickled objects also depend on the version of Python."""
    file = tmp_path / "wing.asb"
    wing = asb.Wing()
    versions = {
        "asb_version": asb.__version__,
        "python_version": f"{sys.version_info[0]}.{sys.version_info[1]}.99",
    }

    def get_warnings(**metadata):
        wing._asb_metadata = {**versions, **metadata}
        with open(file, "wb") as f:
            dill.dump(wing, f)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            asb.load(file, verbose=False, allow_pickle=True)
        return [str(w.message).split(",")[0] for w in record]

    assert get_warnings() == []
    assert get_warnings(python_version="3.1.0", asb_version="4.0.0") == [
        "This object was saved with Python 3.1.0",
        "This object was saved with AeroSandbox 4.0.0",
    ]


def _save_and_load(x, tmp_path):
    """
    Return a copy of `x`, by way of a Wing in a file. (In its options, since elsewhere, it would store integers as
    floats.)
    """
    wing = asb.Wing()
    wing.analysis_specific_options = {"x": x}
    wing.save(tmp_path / "x.asb", verbose=False)
    return asb.load(tmp_path / "x.asb", verbose=False).analysis_specific_options["x"]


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
        {1: "a", (2, 3): "b", None: "c", asb.AVL: {"d_spacing_function": np.cosspace}},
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
    ids=lambda x: re.sub(" at 0x[0-9a-fA-F]+", "", repr(x)),  # The same in each process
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
                        control_surfaces=[asb.ControlSurface(deflection_deg=5)],
                    )
                    for y in (0, 3)
                ],
                analysis_specific_options={
                    asb.LiftingLine: {"spanwise_spacing_function": np.sinspace}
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
        asb.OperatingPoint(velocity=10, alpha_deg=5),
        spanwise_resolution=2,
        chordwise_resolution=2,
    )
    results = vlm.run()
    vlm.save(tmp_path / "vlm.asb", verbose=False)
    loaded = asb.load(tmp_path / "vlm.asb", verbose=False)

    assert loaded == vlm
    assert (
        loaded.airplane == vlm.airplane
    )  # The airplane with its parts placed, as the analysis has it
    assert loaded.airplane.wings == airplane.wings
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
    assert isinstance(loaded, asb.InterpolatedModel)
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
        force_per_length=1.0,
        n_points=5,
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
    "AeroSandboxFutureWarning",
    "AirplaneWake",  # AeroBuildup's wakes, made again by each analysis
    "Array",
    "BillOfMaterials",  # A table of aerosandbox.manufacturing, made again from the airplane
    "BillOfMaterialsSheet",  # A sheet source of the drawings of `aerosandbox.manufacturing`, made again from the airplane
    "BlackBox",
    "BoardPlan",
    "CasadiEngine",
    "ClosedSurface",  # A result of Airplane.closed_surface(), made again from the airplane
    "Constraint",
    "Dimension",  # The drawings of `aerosandbox.manufacturing`, made again from the airplane
    "DrawingPackage",
    "DrawingStyle",
    "Dual",
    "Engine",
    "Figure3D",
    "Finding",  # A result of `mfg.check()`, made again from the airplane
    "Findings",
    "DesignReview",  # The result of `asb.review()`, made again from the airplane
    "GFG",
    "HotWireCut",  # Hot-wire cutting in `aerosandbox.manufacturing`, made again from the wing
    "HotWireMachine",
    "HotWireTemplate",
    "ImplicitAnalysis.ImplicitAnalysisInitError",
    "IncidenceGauge",  # The building jigs of `aerosandbox.manufacturing`, made again from the airplane
    "Jigs",
    "Known",  # A type in the example `range_and_fuel.py` of the agent skill
    "LogAutoMinorLocator",
    "MassTable",
    "MultistartResult",  # A result of `Opti.solve_multistart()`, made again by solving
    "NaturalUnivariateSpline",
    "NestedPart",  # A part on a sheet of `mfg.nest()`, made again from the airplane
    "NoValueYet",
    "Node",
    "Notes",
    "OldMember",  # The old name of a private member, in its class
    "Operation",
    "Opti",
    "Opti.SolveError",
    "OptiSol",
    "OptimizationState",
    "OuterSurface",  # A result of the CAD of a wing or fuselage (geometry/_cad.py), made again from it
    "PartsAtScale",
    "Problem",
    "RequirementsReport",  # A result of `OptiSol.requirements()`, made again from the solution
    "Scene",  # What a drawing's view shows (manufacturing/outputs/_visibility.py), made again from the parts
    "SectionView",
    "Sheet",
    "Solid",  # A part's faces in a view, for `Scene`
    "SparSchedule",
    "StalePartError",  # An error of unsolved arrays
    "StockSheet",  # A sheet of `mfg.nest()`, made again from the airplane
    "SweepResult",  # A result of `Opti.solve_sweep()`, made again by solving
    "Switch",  # A step of a problem that can switch, in the report of `opti.check()` (optimization/_graph_check.py)
    "ThickenedEdge",  # In an OuterSurface
    "ThreeView",
    "Timer",
    "TitleBlock",
    "Trim.TrimError",
    "Unsolved",
    "View",
    "WingPlan",
    "WingStrips",
    "WingStructureGenerator",
    "WingWake",
    "XFoil.XFoilError",
}


def test_all_classes_are_known():
    """
    Each public class in the source code of AeroSandbox, outside its tests, is either known to `_data_format`, or
    listed in `_NOT_OBJECTS`. If this fails for a new class of AeroSandbox objects, `import aerosandbox` does not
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

    root = Path(asb.__file__).parent
    for file in root.rglob("*.py"):
        if not any(part.startswith("test_") for part in file.relative_to(root).parts):  # Not the tests' own files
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
            asb.PropellerXSec(radius=r, chord=0.02, twist_deg=t, airfoil=airfoil)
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


def _run_rotor_noise():
    noise = asb.RotorNoise(
        _run_propeller(),
        observer_positions=np.array([[1.0, 0, 1], [0, 0.5, 2]]),
        n_harmonics=3,
    )
    noise.results = noise.run()
    return noise


def _make_slipstream():
    op_point = asb.OperatingPoint(velocity=10)
    propeller = _make_propeller()
    results = asb.BladeElementMomentum(propeller, op_point, rpm=6000, radial_resolution=5).run()
    return asb.PropellerSlipstream(propeller, op_point, dict(results), n_terms=2)


def _made(analysis_class, op_point=None, **kwargs):
    """
    Return an analysis of the airplane of `_make_airplane()`, not run.
    """
    if op_point is None:
        op_point = asb.OperatingPoint(velocity=12, alpha_deg=4)
    return analysis_class(_make_airplane(), op_point, **kwargs)


def _run(analysis_class, op_point=None, **kwargs):
    """
    Return an analysis that has its own results as an attribute.
    """
    analysis = _made(analysis_class, op_point, **kwargs)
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


def _material():
    return asb.structures.Material(
        elastic_modulus=71e9,
        shear_modulus=27e9,
        density=2810,
        axial_strength=460e6,
        shear_strength=270e6,
    )


def _section(cls):
    return cls(
        width=0.1,
        height=0.05,
        cap_thickness=np.array([2e-3, 1e-3]),
        web_thickness=1e-3,
        cap_material=_material(),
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
        asb.AeroBuildup, asb.OperatingPoint(velocity=12, alpha_deg=np.linspace(0, 5, 3))
    ).results["wing_aero_components"][0],
    "AeroelasticAnalysis": lambda: _run(
        asb.AeroelasticAnalysis,
        EI=1e3,
        GJ=1e3,
        axis_x_over_c=0.35,
        spanwise_resolution=2,
        chordwise_resolution=1,
    ),
    "Airfoil": lambda: asb.Airfoil("sd7037"),
    "AirfoilInviscid": lambda: asb.AirfoilInviscid(
        asb.Airfoil("naca2412").repanel(20), asb.OperatingPoint(velocity=1, alpha_deg=3)
    ),
    "Airplane": _make_airplane,
    "Atmosphere": lambda: asb.Atmosphere(altitude=np.linspace(0, 1e4, 3)),
    "BladeElementMomentum": _run_propeller,
    "BoxSection": lambda: _section(asb.structures.BoxSection),
    "CantileverBeam": lambda: asb.structures.CantileverBeam(
        y=np.linspace(0, 1, 5), EI=1e3, GJ=1e3, point_masses={0.5: 1.0}
    ),
    "ControlSurface": lambda: asb.ControlSurface(deflection_deg=5),
    **{
        name: functools.partial(_solve_dynamics, getattr(asb, name))
        for name in vars(asb)
        if name.startswith("Dynamics")
    },
    "Fuselage": lambda: _make_airplane().fuselages[0],
    "FuselageXSec": lambda: asb.FuselageXSec(width=1, height=2),
    "IBeamSection": lambda: _section(asb.structures.IBeamSection),
    "InterpolatedModel": lambda: asb.InterpolatedModel(
        {"a": np.linspace(0, 1, 4), "b": np.linspace(0, 1, 5)}, np.ones((4, 5))
    ),
    "KulfanAirfoil": lambda: asb.KulfanAirfoil("sd7037"),
    "LiftingLine": lambda: _run(asb.LiftingLine),
    "LiftingLine.AeroComponentResults": lambda: asb.LiftingLine(
        _make_airplane(), asb.OperatingPoint(velocity=12, alpha_deg=4)
    )._wing_aerodynamics(),
    "MassProperties": lambda: asb.mass_properties_of_sphere(mass=3, radius=1),
    "Material": _material,
    "NonlinearLiftingLine": lambda: _run(
        asb.NonlinearLiftingLine, spanwise_resolution=2
    ),
    "OperatingPoint": lambda: asb.OperatingPoint(velocity=np.linspace(1, 2, 3)),
    "PerfectGas": lambda: _get_class("PerfectGas")().process(
        "isentropic", new_pressure=2e5
    ),
    "Polygon": lambda: _get_class("Polygon")([[0, 0], [1, 0], [0, 1]]),
    "Propeller": _make_propeller,
    "PropellerSlipstream": _make_slipstream,
    "PropellerXSec": lambda: _make_propeller().xsecs[0],
    "RotorNoise": _run_rotor_noise,
    "Propulsor": lambda: asb.Propulsor(radius=2),
    "Frame": lambda: asb.Frame([1, 0, 0], axis="y", angle_deg=5, on=asb.On(1)),
    "On": lambda: asb.On(0.5, 0.25, side="upper"),
    "Group": lambda: asb.Group(
        frame=asb.Frame(axis=[1, 0, 0], angle_deg=30), parts=[asb.Propulsor()]
    ),
    "Volume": lambda: asb.Volume(shape=asb.Box([1, 2, 3]), density=100),
    "Box": lambda: asb.Box([1, 2, 3]),
    "Cylinder": lambda: asb.Cylinder(radius=0.1, length=1),
    "Ellipsoid": lambda: asb.Ellipsoid([1, 2, 3]),
    "Mesh": lambda: asb.Mesh(np.eye(3), [[0, 1, 2]]),
    "SparBox": lambda: asb.SparBox(front_x_over_c=0.2, rear_x_over_c=0.6),
    "Extrusion": lambda: asb.Extrusion([[0, 0], [0.1, 0], [0, 0.05]], thickness=1e-3, marks=[[[0, 0], [0.05, 0]]]),
    "Sweep": lambda: asb.Sweep(section=(3e-3, 0.3e-3), path=[[0, 0, 0], [0, 1, 0]]),
    "BRep": lambda: asb.BRep(pytest.importorskip("cadquery").Solid.makeBox(0.1, 0.2, 0.3)),
    "Stock": lambda: _get_class("Stock")("balsa", "sheet", density=160, thickness=1.6e-3, sold_as=(0.9, 0.08)),
    "FormedSheet": lambda: asb.FormedSheet([[[0, 0, 0], [0.1, 0, 0]], [[0, 0.5, 0], [0.1, 0.5, 0.01]]], thickness=1e-3),
    "WingStructure": lambda: _get_class("WingStructure")(items=[_get_class("Ribs")(stations=[0, 1], stock=_stock())]),
    "Ribs": lambda: _get_class("Ribs")(stations=[0, 0.5], stock=_stock(), tabs=_get_class("JigTabs")(datum_z=-0.01)),
    "JigTabs": lambda: _get_class("JigTabs")(datum_z=-0.01),
    "Layer": lambda: _get_class("Layer")(_stock(), ends_at=0.6),
    "SparCap": lambda: _get_class("SparCap")(x_over_c=0.25, layers=[_get_class("Layer")(_stock())]),
    "Spar": lambda: _get_class("Spar")(_stock(), x_over_c=0.3),
    "ShearWeb": lambda: _get_class("ShearWeb")(_stock()),
    "Skin": lambda: _get_class("Skin")(_stock(), chord=(0, 0.3)),
    "Film": lambda: _get_class("Film")(_stock()),
    "LeadingEdge": lambda: _get_class("LeadingEdge")(_stock()),
    "TrailingEdge": lambda: _get_class("TrailingEdge")(_stock()),
    "ControlSurfaceSplit": lambda: _get_class("ControlSurfaceSplit")("Aileron", gap=1e-3, bevel_deg=30),
    "SkinSection": lambda: asb.structures.SkinSection(
        asb.Airfoil("naca2412"), chord=1, skin_thickness=1e-3, material=_material()
    ),
    "TransverseGustPitchControl": lambda: _get_class("TransverseGustPitchControl")(
        reduced_time=np.linspace(0, 10, 20), gust_profile=np.ones(20), velocity=1
    ),
    "Trim": _trim,
    "LinearizedFlight": lambda: asb.Trim(
        _make_airplane(),
        asb.OperatingPoint(velocity=12),
        asb.MassProperties(mass=1, x_cg=0.06, Ixx=0.02, Iyy=0.03, Izz=0.05),
        controls=["Elevator"],
    ).linearize(),
    "TubeSection": lambda: asb.structures.TubeSection(
        diameter=0.1, wall_thickness=1e-3, material=_material()
    ),
    "TubeSparBendingStructure": lambda: _get_class("TubeSparBendingStructure")(
        length=1,
        diameter_function=0.1,
        wall_thickness_function=0.01,
        force_per_length=1.0,
        point_forces={0.5: 1.0},
        n_points=5,
    ),
    "UniformFluid": lambda: asb.UniformFluid(
        density=1026, dynamic_viscosity=1.22e-3, speed_of_sound=1507, pressure=111390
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
    "Mission": "contains functions",
    "BatteryCell": "contains functions (its open-circuit voltage)",
}


def _stock():
    return _get_class("Stock")("balsa", "strip", density=160, thickness=1.6e-3, width=3e-3)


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
    copy = x.copy()  # It shares nothing that can change
    assert not _parts_that_can_change(copy).keys() & _parts_that_can_change(x).keys()
    if not isinstance(x, asb.InterpolatedModel):  # Its `fill_value` is NaN
        assert copy == x
    x.save(tmp_path / "x.asb", verbose=False)
    y = asb.load(tmp_path / "x.asb", verbose=False)
    assert type(y) is type(x)
    y.save(tmp_path / "y.asb", verbose=False)
    assert (tmp_path / "x.asb").read_text() == (tmp_path / "y.asb").read_text()

    for analysis in [*_implicit_analyses(x), *_implicit_analyses(y)]:
        for key in ("_opti", "sol"):  # The optimization environment is not saved
            analysis.__dict__.pop(key, None)
    if not isinstance(x, asb.InterpolatedModel):  # Its `fill_value` is NaN
        assert x == y


# Analyses of `_EXAMPLES` as their constructors make them, before any method runs
_NOT_RUN = {
    "AeroBuildup": lambda: _made(asb.AeroBuildup),
    "AeroelasticAnalysis": lambda: _made(
        asb.AeroelasticAnalysis,
        EI=1e3,
        GJ=1e3,
        axis_x_over_c=0.35,
        spanwise_resolution=2,
        chordwise_resolution=1,
    ),
    "BladeElementMomentum": lambda: asb.BladeElementMomentum(
        _make_propeller(),
        asb.OperatingPoint(velocity=np.linspace(0, 12, 3)),
        rpm=6000,
        radial_resolution=5,
    ),
    "LiftingLine": lambda: _made(asb.LiftingLine),
    "NonlinearLiftingLine": lambda: _made(
        asb.NonlinearLiftingLine, spanwise_resolution=2
    ),
    "RotorNoise": lambda: asb.RotorNoise(
        _run_propeller(),
        observer_positions=np.array([[1.0, 0, 1], [0, 0.5, 2]]),
        n_harmonics=3,
    ),
    "VortexLatticeMethod": lambda: _made(
        asb.VortexLatticeMethod, spanwise_resolution=2, chordwise_resolution=2
    ),
}

# Methods that the test below doesn't call: they draw, write files, make new objects, or run another program
_NOT_CALLED = (
    "draw",
    "plot",
    "export",
    "save",
    "write",
    "show",
    "render",
    "copy",
    "generate_polars",
)


@pytest.mark.parametrize("name", _EXAMPLES)
def test_methods_keep_only_declared_results(name):
    """
    What the methods of an object keep on it for later queries, such as the results of `run()`, is named in the
    `_results` of its class, so that it is not in the object's tree for JAX and PyTorch: the tree is the same after a
    method runs. Each public method that takes no arguments runs here.
    """
    x = _NOT_RUN.get(name, _EXAMPLES[name])()
    at_construction = set(vars(x))
    leaves, (_, layout) = common._to_tree(x)
    for method in sorted(dir(type(x))):
        attribute = inspect.getattr_static(type(x), method)
        if (
            method.startswith("_")
            or any(word in method for word in _NOT_CALLED)
            or isinstance(attribute, property)
            or not callable(attribute)
        ):
            continue
        f = getattr(x, method)
        try:
            parameters = inspect.signature(f).parameters.values()
        except (TypeError, ValueError):
            continue
        if any(p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in parameters):
            continue
        try:
            f()
        except Exception:  # Such as a query that needs another input
            continue
    declared = {n for c in type(x).__mro__ for n in vars(c).get("_results", ())}
    assert set(vars(x)) - at_construction <= declared
    new, (_, new_layout) = common._to_tree(x)
    assert new_layout.keys == layout.keys and len(new) == len(leaves)



def test_warnings_of_constructors_name_the_users_line():
    """
    A warning of a constructor names the first line outside AeroSandbox, however many of its frames lie between: those
    of a function of AeroSandbox that makes the object, or of a subclass's constructor.
    """
    import inspect

    from aerosandbox.library.regulations.far_part_23 import gust_load_factors

    class MyXSec(asb.WingXSec):
        def __init__(self, chord: float):
            super().__init__(chord=chord)  # Without an airfoil

    with pytest.warns(UserWarning, match="airfoil is not specified") as record:
        MyXSec(chord=1.0)
    line = inspect.getsourcelines(MyXSec.__init__)[1] + 1  # `super().__init__()`
    assert (record[0].filename, record[0].lineno) == (__file__, line)

    with pytest.warns(UserWarning, match="only valid from") as record:
        line = inspect.stack()[0].lineno + 1
        gust_load_factors(1000.0, 16.0, 1.5, 5.0, 60.0, 15.0, altitude=90e3)
    assert (record[0].filename, record[0].lineno) == (__file__, line)


def test_warnings_name_the_users_line_through_a_decorating_context_manager():
    """
    The frames of the standard library between the user's line and AeroSandbox's, such as `contextlib`'s where a context
    manager decorates a function (as `decides_by_values()` decorates `AeroBuildup.run()`), are passed over too.
    """
    import contextlib
    import inspect
    import typing
    import warnings

    from aerosandbox.common import _user_stacklevel

    @contextlib.contextmanager
    def scope():
        yield

    namespace: dict[str, typing.Any] = {
        "__name__": "aerosandbox.fake_module", "warnings": warnings, "_user_stacklevel": _user_stacklevel
    }
    exec("def warn():\n    warnings.warn('from AeroSandbox', UserWarning, stacklevel=_user_stacklevel())", namespace)
    warn = scope()(namespace["warn"])  # Called through contextlib's frame

    with pytest.warns(UserWarning, match="from AeroSandbox") as record:
        line = inspect.stack()[0].lineno + 1
        warn()
    assert (record[0].filename, record[0].lineno) == (__file__, line)


def _wing_and_winglet_with_a_gap() -> asb.Airplane:
    wing = asb.Wing(name="Wing", symmetric=True, xsecs=[asb.WingXSec([0, y, 0], 1) for y in (0, 5)])
    winglet = asb.Wing(name="Winglet", xsecs=[asb.WingXSec([0, 5.05, z], 1) for z in (0, 1)])
    return asb.Airplane(wings=[wing, winglet])


def _wing_with_own_and_plain_airfoils() -> asb.Airplane:
    """A wing whose own airfoil method is ignored between its two cross-sections, which warns in each analysis."""

    class Own(asb.Airfoil):
        def get_aero_from_neuralfoil(self, alpha_deg, Re, mach=0.0, **kwargs):
            return super().get_aero_from_neuralfoil(alpha_deg=alpha_deg, Re=Re, mach=mach, **kwargs)

    xsecs = [
        asb.WingXSec([0, 0, 0], 1, airfoil=Own("naca2412")),
        asb.WingXSec([0, 5, 0], 0.5, airfoil=asb.Airfoil("naca0012")),
    ]
    return asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=xsecs)])


def _save_without_metadata(path: Path) -> Path:
    path.write_bytes(pickle.dumps(asb.MassProperties(mass=1)))
    return path


_OP_POINT = asb.OperatingPoint(velocity=20, alpha_deg=3)


@pytest.mark.parametrize(
    "cause",
    [
        lambda tmp: asb.VortexLatticeMethod(_wing_and_winglet_with_a_gap(), _OP_POINT).run(),
        lambda tmp: asb.VortexLatticeMethod(_wing_and_winglet_with_a_gap(), _OP_POINT).run_with_stability_derivatives(),
        lambda tmp: asb.AeroBuildup(_wing_with_own_and_plain_airfoils(), _OP_POINT).run(),
        lambda tmp: asb.AeroBuildup(
            _wing_with_own_and_plain_airfoils(), asb.OperatingPoint(velocity=20, alpha_deg=asb.Opti().variable(3))
        ).run(),
        lambda tmp: asb.Trim(
            _wing_with_own_and_plain_airfoils(),
            asb.OperatingPoint(velocity=20),
            asb.MassProperties(mass=5, x_cg=0.25),
            controls=[],
        ),
        lambda tmp: asb.LiftingLine(_wing_with_own_and_plain_airfoils(), _OP_POINT).run(),
        lambda tmp: _wing_and_winglet_with_a_gap().export_XFLR5_xml(
            tmp / "a.xml", mass_props=asb.MassProperties(mass=1, Ixx=1, Iyy=1, Izz=1)
        ),
        lambda tmp: asb.load(_save_without_metadata(tmp / "a.asb"), allow_pickle=True),
        lambda tmp: asb.Opti().variable(),
        lambda tmp: asb.Wing().deepcopy(),
    ],
    ids=[
        "VortexLatticeMethod.run",
        "VortexLatticeMethod.run_with_stability_derivatives",
        "AeroBuildup.run",
        "AeroBuildup in an Opti",
        "Trim",
        "LiftingLine.run",
        "export_XFLR5_xml",
        "load",
        "Opti.variable",
        "deepcopy",
    ],
)
def test_warnings_name_the_users_line(cause, tmp_path):
    """The most common warnings that a user causes name the user's line, however deep in AeroSandbox they are raised."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        cause(tmp_path)
    ours = Path(asb.__file__).parent
    assert any(w.filename == __file__ for w in record)
    assert [
        f"{w.filename}:{w.lineno}: {w.message}"
        for w in record
        if w.filename != __file__ and Path(w.filename).is_relative_to(ours)
    ] == []


def test_warnings_name_the_users_line_after_torch_compile():
    """Once `torch.compile()` was called, PyTorch's frames lie between those of AeroSandbox (see `_dispatch.untraced()`)."""
    torch = pytest.importorskip("torch")
    torch.compile(torch.sin)
    with pytest.warns(UserWarning, match="is ignored between two") as record:
        asb.LiftingLine(_wing_with_own_and_plain_airfoils(), _OP_POINT).run()
    assert {w.filename for w in record} == {__file__}


def _implicit_analyses(x) -> list:
    """Return `x` if it is an implicit analysis, and those among its attributes, such as that of `RotorNoise`."""
    if not isinstance(x, asb.AeroSandboxObject):
        return []
    inner = [a for v in x.__dict__.values() for a in _implicit_analyses(v)]
    return [x, *inner] if isinstance(x, asb.ImplicitAnalysis) else inner


def _parts_that_can_change(x, found: dict | None = None) -> dict:
    """
    Return the objects, lists, dictionaries, and NumPy arrays in `x`, by their `id()`; not the read-only parts that
    an analysis places, which copies share.
    """
    from aerosandbox.common import _ReadOnlyList
    from aerosandbox.geometry.parts import _is_read_only

    found = {} if found is None else found
    if id(x) in found or _is_read_only(x) or type(x) is _ReadOnlyList:
        return found
    if isinstance(x, asb.AeroSandboxObject):
        found[id(x)] = x
        _parts_that_can_change(vars(x), found)
    elif isinstance(x, (dict, list, np.ndarray)):
        found[id(x)] = x
    if isinstance(x, dict):
        x = x.values()
    if isinstance(x, (list, tuple, type({}.values()))):
        for item in x:
            _parts_that_can_change(item, found)
    return found


def _make_wing():
    return asb.Wing(
        name="Wing",
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[0.0, 0, 0],
                chord=1.0,
                airfoil=asb.Airfoil("naca2412"),
                control_surfaces=[asb.ControlSurface("Flap")],
            ),
            asb.WingXSec(
                xyz_le=[0.0, 3, 0], chord=1.0, airfoil=asb.KulfanAirfoil("naca0010")
            ),
        ],
        analysis_specific_options={asb.AeroBuildup: {"include_wave_drag": False}},
    )


def _make_fuselage():
    return asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[x, 0.0, 0], radius=r)
            for x, r in ((0.0, 0.1), (1.0, 0.2))
        ]
    )


def _make_mass_properties():
    return asb.MassProperties(mass=np.array([1.0, 2]), x_cg=np.array([0.0, 1]))


# Each method that returns a new object: a function that makes an object, and one that calls the method
_NEW_OBJECTS = {
    "Airplane.with_control_deflections": (
        _make_airplane,
        lambda x: x.with_control_deflections(deflections_deg={"Elevator": 5}),
    ),
    "Wing.translate": (_make_wing, lambda x: x.translate([1, 0, 0])),
    "Wing.subdivide_sections": (_make_wing, lambda x: x.subdivide_sections(2)),
    "Wing.deform": (_make_wing, lambda x: x.deform(xyz_displacements=[0, 0, 0.1])),
    "WingXSec.translate": (
        lambda: _make_wing().xsecs[0],
        lambda x: x.translate([1, 0, 0]),
    ),
    "Fuselage.translate": (_make_fuselage, lambda x: x.translate([1, 0, 0])),
    "Fuselage.subdivide_sections": (_make_fuselage, lambda x: x.subdivide_sections(2)),
    "FuselageXSec.translate": (
        lambda: _make_fuselage().xsecs[0],
        lambda x: x.translate([1, 0, 0]),
    ),
    "Propulsor.translate": (
        lambda: asb.Propulsor(xyz_c=np.zeros(3)),
        lambda x: x.translate([1, 0, 0]),
    ),
    "KulfanAirfoil.normalize": (
        lambda: asb.KulfanAirfoil("naca0010"),
        lambda x: x.normalize(),
    ),
    "KulfanAirfoil.set_TE_thickness": (
        lambda: asb.KulfanAirfoil("naca0010"),
        lambda x: x.set_TE_thickness(0.01),
    ),
    "OperatingPoint.get_new_instance_with_state": (
        lambda: asb.OperatingPoint(asb.Atmosphere(altitude=np.zeros(2)), velocity=10.0),
        lambda x: x.get_new_instance_with_state({"velocity": 30.0}),
    ),
    "Dynamics.get_new_instance_with_state": (
        lambda: asb.DynamicsPointMass1DHorizontal(
            mass_props=asb.MassProperties(mass=1), x_e=np.zeros(2), u_e=np.ones(2)
        ),
        lambda x: x.get_new_instance_with_state({"x_e": np.ones(2)}),
    ),
    "MassProperties * 2": (_make_mass_properties, lambda x: x * 2),
    "-MassProperties": (_make_mass_properties, lambda x: -x),
    "MassProperties / 2": (_make_mass_properties, lambda x: x / 2),
}


@pytest.mark.parametrize("name", _NEW_OBJECTS)
def test_new_objects_share_nothing_that_can_change(name):
    """
    Changing an object that a method returns, such as deflecting a control surface of a translated wing, never changes the
    object that it came from. (Before AeroSandbox 5, they shared parts.)
    """
    make, method = _NEW_OBJECTS[name]
    x = make()
    assert (
        not _parts_that_can_change(method(x)).keys() & _parts_that_can_change(x).keys()
    )


def test_copies_stay_in_the_same_problem():
    """
    Copies keep the variables of an `Opti`, so a solve goes through them, and tensors of PyTorch, with their gradients.
    `deepcopy()` is the same as `copy()`, and works until version 6.
    """
    opti = asb.Opti()
    chord = opti.variable(init_guess=1.0, lower=0.1)

    def make_airplane(chord):
        wing = _make_wing()
        for xsec in wing.xsecs:
            xsec.chord = chord
        return asb.Airplane(wings=[wing])

    airplane = make_airplane(chord)
    copies = [
        airplane.copy(),
        airplane.with_control_deflections(deflections_deg={"Flap": 5}),
        asb.Airplane(wings=[airplane.wings[0].translate([1, 0, 0])]),
        asb.Airplane(wings=[airplane.wings[0].subdivide_sections(2)]),
    ]
    opti.minimize(chord)
    opti.subject_to([x.wings[0].area() >= 9 for x in copies])  # Each is 6 * chord
    assert opti.solve(verbose=False)(chord) == pytest.approx(1.5)

    torch = pytest.importorskip("torch")
    chord = torch.tensor(1.0, requires_grad=True)
    airplane = make_airplane(chord)
    copy = airplane.copy()
    assert copy.wings[0].xsecs[0].chord is airplane.wings[0].xsecs[0].chord
    copy.wings[0].area().backward()
    assert chord.grad is not None
    assert float(chord.grad) == pytest.approx(6)

    with pytest.warns(DeprecationWarning, match="copy"):
        assert airplane.deepcopy() == airplane


def test_objects_are_trees_of_libraries_imported_later(monkeypatch, tmp_path):
    """
    AeroSandbox imports neither JAX nor PyTorch. When one of them was imported since, the next object that is made, also
    by `load()`, registers all classes with it, and classes that are made after that register themselves.
    """
    asb.Wing().save(tmp_path / "wing.asb", verbose=False)
    registered = []
    monkeypatch.setitem(common._REGISTER, "asb_tree_library", registered.append)
    monkeypatch.setitem(common._registered, "asb_tree_library", set())
    monkeypatch.setattr(common, "_not_loaded", ["asb_tree_library"])
    asb.Wing()
    assert registered == []

    monkeypatch.setitem(
        sys.modules, "asb_tree_library", types.ModuleType("asb_tree_library")
    )
    asb.load(tmp_path / "wing.asb", verbose=False)
    assert {asb.Airplane, asb.Wing, asb.KulfanAirfoil, asb.AeroBuildup} <= set(
        registered
    )
    assert common._not_loaded == []

    class MyObject(asb.AeroSandboxObject):
        def __init__(self):
            pass

    assert registered[-1] is MyObject


def test_objects_made_under_torch_compile():
    """
    `torch.compile()` takes a function that makes objects as one graph, also as the first use of AeroSandbox in a new
    process that imported PyTorch first, and does not compile it again when a module is imported since (as compiling
    does).
    """
    torch = pytest.importorskip("torch")
    if not torch._dynamo.is_dynamo_supported():
        pytest.skip("torch.compile() does not work with this Python")
    code = """
import sys, types, torch, aerosandbox as asb

def f(m):
    total = asb.MassProperties(mass=m, x_cg=m, Ixx=m) + asb.MassProperties(mass=2 * m, y_cg=m)
    return torch.as_tensor(total.inertia_tensor).sum() + total.x_cg

m = torch.tensor(3.0, dtype=torch.float64)
compiled = torch.compile(f, backend="eager", fullgraph=True)
with torch._dynamo.config.patch(error_on_recompile=True):
    first = compiled(m)
    sys.modules["asb_new_module"] = types.ModuleType("asb_new_module")
    print(float(first), float(compiled(m)), float(f(m)))
"""
    run = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(asb.__file__).parents[1],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    first, again, eager = map(float, run.stdout.split())
    assert first == pytest.approx(eager) and again == pytest.approx(eager)


def test_integers_stay_and_are_floats_in_trees(tmp_path):
    """
    Objects store integers as given, also in files, so that a count of a user's analysis works. In the tree of an object,
    they are floats, so that JAX and PyTorch can take derivatives by them, except booleans and the counts and indices
    that a class names in `_decides_the_model`.
    """
    from aerosandbox import common

    class Points(asb.ImplicitAnalysis):
        @asb.ImplicitAnalysis.initialize
        def __init__(self, a, n_points: int = 5):
            self.n_points = n_points
            self.x = self.opti.variable(init_guess=np.ones(n_points))
            self.opti.subject_to(self.x**2 == a + np.linspace(0, 1, self.n_points))

        def first(self):
            return [self.x[i] for i in range(self.n_points)]

    assert Points(2.0, n_points=4).first()[-1] == pytest.approx(3**0.5)

    xsec = asb.WingXSec(xyz_le=[0, 1, 0], chord=1, twist_deg=np.int64(0))
    assert type(xsec.chord) is int and xsec.xyz_le.dtype == int
    numbers = [x for x in common._to_tree(xsec)[0] if not isinstance(x, asb.AeroSandboxObject)]
    assert len(numbers) == 3 and all(np.asarray(x).dtype == float for x in numbers)
    wing = asb.Wing(color=(1, 0, 0), xsecs=[xsec], symmetric=True)
    wing.save(tmp_path / "wing.asb", verbose=False)
    loaded = asb.load(tmp_path / "wing.asb", verbose=False)
    assert type(loaded.color[0]) is int and type(loaded.xsecs[0].chord) is int and loaded.symmetric is True
    analysis = asb.VortexLatticeMethod(
        _make_airplane(),
        asb.OperatingPoint(velocity=10),
        spanwise_resolution=2,
        chordwise_resolution=2,
    )
    assert type(analysis.spanwise_resolution) is int


def test_copies_of_trees_with_other_values():
    """
    JAX and PyTorch put other things than numbers into a tree, such as None, or integers for the axes of `vmap()`, which
    stay integers. A copy of it is still the same tree.
    """
    jax = pytest.importorskip("jax")
    wing = _make_wing()
    nothing = jax.tree.map(lambda x: None, wing)
    assert nothing.copy() == nothing
    assert jax.tree.structure(nothing.copy()) == jax.tree.structure(nothing)

    axes = jax.tree.map(lambda x: 0, wing)
    assert {type(x) for x in jax.tree.leaves(axes)} == {int}
    wings = jax.tree.map(lambda x: jax.numpy.stack([x, 2 * x]), wing)
    areas = jax.vmap(lambda w: w.area(), in_axes=(axes,))(wings)
    assert areas == pytest.approx(
        [wing.area(), jax.tree.map(lambda x: 2 * x, wing).area()]
    )

    pytree = pytest.importorskip("torch.utils._pytree")
    dims = pytree.tree_map(lambda x: 0, wing)
    assert {type(x) for x in pytree.tree_leaves(dims)} == {int}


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


def test_save_trim_with_other_analysis(tmp_path):
    """
    `Trim.analysis` can only be saved as data if a file with it can be loaded.
    """
    trim = _trim()
    model = asb.InterpolatedModel(np.arange(3.0), np.arange(3.0))
    for analysis in (
        asb.AVL,
        asb.Airfoil,
        functools.partial(asb.AVL, avl_command="avl"),
        functools.partial(model),
        functools.partial(asb.LiftingLine, asb.AeroBuildup),
        lambda **kwargs: None,
    ):
        trim.analysis = analysis
        with pytest.raises(TypeError, match=r"`Trim\.analysis"):
            trim.save(tmp_path / "trim.asb")


def test_save_results_in_airplane(tmp_path):
    """
    An airplane can carry the results of several analyses, whose components keep their own class.
    """
    airplane = _make_airplane()
    op_point = asb.OperatingPoint(velocity=12, alpha_deg=4)
    airplane.buildup = asb.AeroBuildup(airplane, op_point).run()
    lifting_line = asb.LiftingLine(airplane, op_point)
    airplane.lifting_line = lifting_line.run()
    airplane.loads = lifting_line.get_spanwise_loads()  # Of a subclass of the results, saved as a dictionary too
    airplane.save(tmp_path / "airplane.asb", verbose=False)
    loaded = asb.load(tmp_path / "airplane.asb", verbose=False)
    assert loaded == airplane
    for component, cls in [
        (loaded.buildup["wing_aero_components"][0], asb.AeroBuildup),
        (loaded.lifting_line["wing_aero_components"][0], asb.LiftingLine),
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


_audit_log = None  # A list, while `observe_loading()` is active


def _audit_hook(event, args):
    # Coverage tools cause "builtins.id"
    if _audit_log is not None and not event.startswith(("object.", "builtins.id")):
        _audit_log.append((event, str(args)))


@contextlib.contextmanager
def observe_loading(file):
    """
    List what happens within this context, except for opening `file` once: the constructors of
    AeroSandbox classes that run, and Python's audit events (e.g., opening files, importing, `exec()`).
    """
    global _audit_log
    if _audit_hook not in _installed_hooks:  # A hook cannot be removed
        sys.addaudithook(_audit_hook)
        _installed_hooks.append(_audit_hook)

    actions = []

    def observe(cls, init):
        @functools.wraps(init)
        def observed(self, *args, **kwargs):
            actions.append(("constructor", cls.__name__))
            return init(self, *args, **kwargs)

        # The arguments that AeroSandbox reads from the signature, and keeps, are still those of the class
        setattr(observed, "__signature__", inspect.signature(init, follow_wrapped=False))
        return observed

    with pytest.MonkeyPatch.context() as monkeypatch:
        for cls in _data_format._get_classes().values():
            if "__init__" in vars(cls):
                monkeypatch.setattr(cls, "__init__", observe(cls, cls.__init__))
        _audit_log = []
        try:
            yield actions
        finally:
            events, _audit_log = _audit_log, None
            opened = [e for e in events if e[0] == "open" and repr(str(file)) in e[1]]
            assert len(opened) == 1
            actions.extend(e for e in events if e not in opened)


_installed_hooks = []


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
        '{"$object": "Wing", "x": {"$array": [0], "dtype": "object", "shape": [1]}}',
        '{"$object": "Wing", "x": {"$array": [0], "dtype": "float64", "shape": [2]}}',
        '{"$object": "Wing", "x": {"$scalar": "abc", "dtype": "float64"}}',
        '{"$object": "Wing", "x": {"$tuple": [1], "extra": 1}}',
        '{"$object": "Wing", "x": {"$unknown": 1}}',
        '{"$object": "Wing", "x": {"$scalar": 1, "dtype": "object"}}',
        '{"$object": "Wing", "x": {"$ref": 1}}',
        '{"$object": "Wing", "$id": 1, "x": {"$object": "Wing", "$id": 1}}',
        '{"$object": "Wing", "$id": "1"}',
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
    with observe_loading(file) as actions, pytest.raises(ValueError, match="evil.asb"):
        asb.load(file)
    assert actions == []


def test_load_does_not_run_methods(tmp_path, monkeypatch):
    """
    Loading calls no constructor, no `repr()`, and no property setter, and an attribute can't replace
    a method or a property, neither when loading nor when saving.
    """

    def fail(*args, **kwargs):
        raise AssertionError("Loading a file ran a method.")

    monkeypatch.setattr(asb.KulfanAirfoil, "__init__", fail)
    monkeypatch.setattr(asb.KulfanAirfoil, "coordinates", property(fail, fail))
    file = tmp_path / "airfoil.asb"
    text = (
        '{"format": "AeroSandbox", "format_version": 1, "object": '
        '{"$object": "KulfanAirfoil", "name": "a"}}'
    )
    file.write_text(text)
    with pytest.warns(UserWarning, match="AeroSandbox None"):
        airfoil = asb.load(file)  # It has no weights, so `repr()` or `==` would fail
    assert vars(airfoil).keys() == {"name", "_asb_metadata"}

    for name in ("coordinates", "repanel", "__class__", "__eq__", "_repr_html_"):
        file.write_text(text.replace('"name"', f'"{name}"'))
        with pytest.raises(ValueError, match=f"{name}.* is not a valid attribute"):
            asb.load(file)
        airfoil.__dict__[name] = 1
        with pytest.raises(TypeError, match=f"KulfanAirfoil.{name}` is not"):
            airfoil.save(file)
        del airfoil.__dict__[name]


def test_files_hold_only_declared_internal_attributes(tmp_path):
    """
    A file holds the public attributes of an object, and those with an underscore that its class declares as data
    (`_private_data`), such as the turned axes of a placed wing. One with another, such as one that a later version
    renamed, raises an error that names it, rather than load an attribute that nothing reads.
    """
    file = tmp_path / "wing.asb"
    text = '{"format": "AeroSandbox", "format_version": 2, "object": {"$object": "Wing", "_x_axis": [0, 1, 0]}}'
    file.write_text(text)
    with pytest.warns(UserWarning, match="AeroSandbox None"):
        assert asb.load(file, verbose=False)._x_axis == [0, 1, 0]
    file.write_text(text.replace("_x_axis", "_old_axis"))
    with pytest.raises(ValueError, match="`Wing` in it has the internal attribute '_old_axis'"):
        asb.load(file, verbose=False)
    wing = asb.Wing()
    wing._mine = 1
    with pytest.raises(TypeError, match=r"`Wing._mine` has an underscore.*name the attribute without the underscore"):
        wing.save(file, verbose=False)


def _call(name, /, *args, **keywords):
    """
    Return the entry for a class with options in a file.
    """
    return {"$partial": {"$class": name}, "args": list(args), "keywords": keywords}


def _open_file(path):
    """
    Return the entry for a function that opens a file if it is called, by way of two constructors.
    """
    model = {
        "$object": "FittedModel",
        "model": {"$class": "Airfoil"},
        "parameters": path,
    }
    return _call("TubeSparBendingStructure", 1.0, model)


def _memory(address):
    """
    Return the entry for an object that NumPy takes for an array at any address in memory.
    """
    return {
        "$object": "Polygon",
        "__array_interface__": {
            "data": {"$tuple": [address, False]},
            "shape": {"$tuple": [3]},
            "typestr": "<f8",
            "version": 3,
        },
    }


@pytest.mark.parametrize("verbose", [False, True])
@pytest.mark.parametrize(
    "attack",
    [
        # Python calls `keys()` of an object after `**`
        lambda path: {
            "$object": "Trim",
            "analysis": {
                "$partial": {"$class": "LiftingLine"},
                "args": [],
                "keywords": {
                    "$object": "OperatingPoint",
                    "keys": {"$class": "Airplane"},
                },
            },
        },
        lambda path: {
            "$object": "Trim",
            "analysis": {
                "$partial": {"$class": "LiftingLine"},
                "args": [],
                "keywords": {"$object": "OperatingPoint", "keys": _open_file(path)},
            },
        },
        # A class smuggled in as the key of a dictionary
        lambda path: {
            "$object": "Trim",
            "analysis": {
                "$partial": {"$class": "LiftingLine"},
                "args": {"$dict": [[{"$class": "AVL"}, 1]]},
                "keywords": {},
            },
        },
        # `repr()` calls `input_names()`
        lambda path: {"$object": "InterpolatedModel", "input_names": _open_file(path)},
        # Callables in the wrong place, or as part of the options of an analysis
        lambda path: {"$object": "Wing", "x": _open_file(path)},
        lambda path: {"$object": "Wing", "analysis": {"$class": "AeroBuildup"}},
        lambda path: {
            "$object": "Trim",
            "aero": {"analysis": {"$class": "AeroBuildup"}},
        },
        lambda path: {"$object": "Trim", "analysis": {"$class": "Airfoil"}},
        lambda path: {
            "$object": "Trim",
            "analysis": _call("LiftingLine", {"$class": "AVL"}),
        },
        lambda path: {
            "$object": "Trim",
            "analysis": _call("LiftingLine", xyz_ref={"$class": "AeroBuildup"}),
        },
        lambda path: {"$object": "Wing", "x": {"$function": "cosspace"}},
        # Reading memory
        lambda path: _memory(4096),
        lambda path: {"$object": "OperatingPoint", "velocity": _memory(4096)},
        lambda path: {
            "$object": "Wing",
            "xsecs": [{"$object": "WingXSec", "xyz_le": _memory(4096)}],
        },
        # Hashing and comparing
        lambda path: {"$object": "Wing", "x": {"$dict": [[{"$object": "Wing"}, 1]]}},
        lambda path: {"$object": "Wing", "x": {"$dict": [[[], 1]]}},
    ],
)
def test_load_refuses_attacks(tmp_path, attack, verbose):
    """
    Attacks that a reviewer found on an earlier version of the format, and variants of them.
    """
    secret = tmp_path / "secret.dat"
    asb.Airfoil("naca0012").write_dat(secret)
    file = tmp_path / "evil.asb"
    contents = {
        "format": "AeroSandbox",
        "format_version": 1,
        "asb_version": asb.__version__,
        "object": attack(str(secret)),
    }
    file.write_text(json.dumps(contents))
    with observe_loading(file) as actions, pytest.raises(ValueError, match="evil.asb"):
        asb.load(file, verbose=verbose)
    assert actions == []


def _random_entry(rng, path):
    """
    Return a random entry of a file, which often is hostile.
    """
    if rng.random() < 0.3:
        return rng.choice([1, -0.5, None, True, "naca0012", path, [], {}, [[1, 2]]])

    def entry():
        return _random_entry(rng, path)

    class_name = rng.choice(["Airplane", "AeroBuildup", "AVL", "Airfoil", "Wing"])
    something_to_call = rng.choice(
        [
            {"$class": class_name},
            _call(class_name),
            _open_file(path),
            {"$function": rng.choice(["cosspace", "eval"])},
        ]
    )
    if rng.random() < 0.3:
        return something_to_call
    if (
        rng.random() < 0.5
    ):  # An object with an attribute that Python, NumPy, or a method may use
        name = rng.choice(
            ["keys"] * 4
            + ["items", "name", "xsecs", "wings", "_opti", "analysis", "$id", "$ref"]
            + ["x_spacing_function", "__array_interface__", "__class__"]
        )
        value = something_to_call if rng.random() < 0.5 else entry()
        return {"$object": class_name, name: value}
    return rng.choice(
        [
            lambda: _call(class_name, entry(), xyz_ref=entry()),
            lambda: {"$partial": entry(), "args": entry(), "keywords": entry()},
            lambda: {"$dict": [[entry(), entry()]]},
            lambda: {"$dict": entry()},
            lambda: {"$tuple": entry()},
            lambda: {"$tuple": [entry(), entry()]},
            lambda: {"$ref": rng.choice([1, 2, 99, [], "1"])},
            lambda: {"$array": entry(), "dtype": "float64", "shape": entry()},
            lambda: {"$scalar": entry(), "dtype": rng.choice(["str", "int8"])},
        ]
    )()


def _find_callables(x, name="", seen=None):
    """
    Return the names of everything within `x` that could run code: functions and classes as values,
    and attributes that replace a method or that Python or NumPy look for.
    """
    seen = {} if seen is None else seen
    if id(x) in seen:
        return []
    seen[id(x)] = x
    if isinstance(x, asb.AeroSandboxObject):
        found = [
            f"{name}.{k}"
            for k in vars(x)
            if k.startswith("__") or callable(getattr(type(x), k, None))
        ]
        return found + _find_callables(vars(x), name, seen)
    if isinstance(x, dict):
        return [
            y for k, v in x.items() for y in _find_callables(v, f"{name}.{k}", seen)
        ]
    if isinstance(x, (list, tuple)):
        return [y for v in x for y in _find_callables(v, name, seen)]
    if isinstance(x, functools.partial):
        inner = _find_callables([x.func, x.args, x.keywords], name, seen)
        return inner or [name]
    return [name] if callable(x) else []


def test_load_altered_files(tmp_path):
    """
    Files with random entries that are replaced or added either raise a ValueError, or load as data that
    can be saved again. Neither runs a constructor, opens another file, or imports anything.
    """
    airplane = _make_airplane()
    airplane.parts[0].xsecs[0].airfoil = airplane.parts[1].xsecs[0].airfoil  # Smaller
    airplane.parts[0].xsecs[1].airfoil = airplane.parts[1].xsecs[0].airfoil
    airplane.trim = asb.Trim(
        airplane,
        asb.OperatingPoint(velocity=12),
        asb.MassProperties(mass=1, x_cg=0.06),
        controls=["Elevator"],
        analysis=functools.partial(
            asb.VortexLatticeMethod,
            spanwise_resolution=2,
            chordwise_spacing_function=np.linspace,
        ),
    )
    file = tmp_path / "airplane.asb"
    airplane.save(file, verbose=False)
    original = file.read_text()

    def find_places(x):
        """Return all lists and dictionaries within `x`, with each of their keys."""
        if not isinstance(x, (dict, list)):
            return []
        places = [(x, k) for k in (x if isinstance(x, dict) else range(len(x)))]
        return places + [place for _, k in places for place in find_places(x[k])]

    secret = tmp_path / "secret.dat"
    asb.Airfoil("naca0012").write_dat(secret)

    rng = random.Random(0)
    n_loaded = 0
    n_files = 200
    for _ in range(n_files):
        contents = json.loads(original)

        places = find_places(contents["object"])
        # Most often, change the entries that may be callables, and their options
        analysis = contents["object"]["trim"]["analysis"]
        likely_places = [(analysis, k) for k in analysis]
        likely_places += [(contents["object"]["trim"], "analysis")]
        for _ in range(rng.choice([1, 1, 1, 3])):
            container, key = rng.choice(
                rng.choice([places, likely_places, likely_places])
            )
            if isinstance(container, dict) and rng.random() < 0.3:
                key = rng.choice(["keys", "analysis", "repr", "__len__", "__array__"])
            container[key] = _random_entry(rng, str(secret))

        file.write_text(json.dumps(contents))
        loaded = None
        with observe_loading(file) as actions:
            try:
                loaded = asb.load(file, verbose=True)
            except ValueError as e:
                assert str(file) in str(e)
        assert actions == [], json.dumps(contents)
        if loaded is not None:
            n_loaded += 1
            assert all(
                name.endswith((".analysis", "_spacing_function"))
                for name in _find_callables(loaded)
            ), json.dumps(contents)
            _data_format.dumps(loaded, {})
    assert 0.05 * n_files < n_loaded < 0.95 * n_files  # Tests both outcomes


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
        '{"format": "AeroSandbox", "format_version": 3, "asb_version": "9.0.0", "object": {"$new": 1}}'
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
    with pytest.raises(
        TypeError,
        match=r"`Wing\.analysis_specific_options\['x'\]\['a'\]` has the NumPy data type",
    ):
        _save_and_load({"a": np.array([None])}, tmp_path)


def test_save_optimization_variables(tmp_path):
    """
    An object with optimization variables cannot be saved as data, but its solution can.
    """
    opti = asb.Opti()
    wing = asb.Wing(xsecs=[asb.WingXSec(chord=opti.variable(init_guess=1))])
    opti.minimize((wing.xsecs[0].chord - 2) ** 2)
    with pytest.raises(ValueError, match=r"`Wing\.xsecs\[0\]\.chord` is known only"):
        wing.save(tmp_path / "wing.asb")

    # CasADi has its own way to pickle them
    with cas.global_pickle_context():
        wing.save(tmp_path / "wing.asb", verbose=False, allow_pickle=True)
    with cas.global_unpickle_context():
        symbolic = asb.load(tmp_path / "wing.asb", verbose=False, allow_pickle=True)
    assert np.is_symbolic(symbolic.xsecs[0].chord)

    solved = opti.solve(verbose=False)(wing)
    solved.save(tmp_path / "wing.asb", verbose=False)
    assert asb.load(tmp_path / "wing.asb", verbose=False) == solved


def test_save_implicit_analysis(tmp_path):
    """
    A solved ImplicitAnalysis can be saved, and keeps its results. It can still be used.
    """
    analysis = asb.AirfoilInviscid(
        asb.Airfoil("naca2412").repanel(20), asb.OperatingPoint(velocity=1, alpha_deg=3)
    )
    opti = analysis.opti
    analysis.save(tmp_path / "analysis.asb", verbose=False)
    assert analysis.opti is opti

    loaded = asb.load(tmp_path / "analysis.asb", verbose=False)
    assert loaded.CL == analysis.CL
    assert loaded.airfoils == analysis.airfoils
    assert isinstance(loaded.opti, asb.Opti)

    class Root(asb.ImplicitAnalysis):  # `dill` pickles it by value, as a class of a script
        @asb.ImplicitAnalysis.initialize
        def __init__(self, a):
            self.x = self.opti.variable(init_guess=1.0)
            self.opti.subject_to(self.x**2 == a)

    Root(4.0).save(tmp_path / "root.asb", verbose=False, allow_pickle=True)
    assert asb.load(tmp_path / "root.asb", verbose=False, allow_pickle=True).x == pytest.approx(2)
    assert loaded == analysis  # Without its `Opti`, which files do not keep


class BentWing(asb.ImplicitAnalysis):
    """
    A user's flight condition: a wing that bends under its own lift, `stiffness * bend + bend**3 == lift`, which takes
    10% of its lift slope per unit of bend, trimmed to carry its weight. Its unknowns, at each speed of a batch: the bend
    and the angle of attack.
    """

    @asb.ImplicitAnalysis.initialize
    def __init__(self, stiffness, velocity, weight=10.0, *, opti: asb.Opti | None = None):
        shape = np.shape(velocity)
        self.bend = self.opti.variable(init_guess=np.zeros(shape), name="bend")
        self.alpha_deg = self.opti.variable(init_guess=np.full(shape, 5.0), scale=5, upper=15, name="alpha_deg")
        self.lift = 0.5 * 1.225 * velocity**2 * 0.5 * 0.1 * self.alpha_deg * (1 - 0.1 * self.bend)
        self.opti.subject_to(self.lift == weight, name="trim")
        self.opti.subject_to(stiffness * self.bend + self.bend**3 == self.lift, name="bending")


def test_implicit_analysis_of_a_user_alone_in_a_design_and_copied(tmp_path):
    """
    The contract of `ImplicitAnalysis`: alone, it solves with numbers and keeps no `Opti`, so it can be copied and
    pickled; a batch gives each point's own solution; in a design, its unknowns are states, named by the scopes it is
    made in, once each; a record starts each one; with no solution alone, `SolveError`.
    """
    alone = BentWing(3.0, 10.0)
    assert not alone.opti_provided and alone.opti.nx == 0  # A new, empty `Opti`, as after `asb.load()`
    assert alone.lift == pytest.approx(10) and alone.bend**3 + 3 * alone.bend == pytest.approx(10)
    for other in (copy.deepcopy(alone), pickle.loads(pickle.dumps(alone)), alone.copy()):
        assert other == alone  # Also without its `Opti`
    batch = BentWing(3.0, np.array([8.0, 10.0]))
    assert batch.alpha_deg == pytest.approx([BentWing(3.0, 8.0).alpha_deg, alone.alpha_deg])
    with pytest.raises(asb.Opti.SolveError):
        BentWing(3.0, 2.0)  # Too slow: more than 15 degrees

    def build(speeds):
        opti = asb.Opti()
        stiffness = opti.variable(init_guess=3.0, lower=0.5, name="stiffness")
        wings = []
        for v in speeds:
            with opti.named("glide", speed=v):
                wings.append(BentWing(stiffness, v))
        opti.minimize(stiffness + sum(w.bend for w in wings))
        return opti, wings

    opti, wings = build([8.0, 12.0])
    assert all(v.is_state for v in opti._variables[1:]) and not opti._variables[0].is_state
    sol = opti.solve(verbose=False)
    assert sol(wings[1].lift) == pytest.approx(10)
    with pytest.raises(TypeError, match=r"`copy\(\)`"):
        copy.deepcopy(wings[0])  # In a problem: its `Opti` is not copied
    with pytest.raises(TypeError, match=r"`pickle` of an `Opti`(?s:.*)`copy\(\)`"):
        pickle.dumps(wings[0])
    assert copy.deepcopy(asb.Opti()).nx == 0  # An empty problem is copied, as before
    assert wings[0].copy().opti is opti
    sol.save(tmp_path / "glide.npz")
    again, wings_again = build([8.0, 10.0, 12.0])
    again.set_initial(tmp_path / "glide.npz")  # By the scopes' speeds: 10 m/s between the two
    start = again.initial()(wings_again[1].alpha_deg)
    assert sol(wings[1].alpha_deg) < start < sol(wings[0].alpha_deg)
    BentWing(opti.variable(init_guess=3.0), 9.0)
    with pytest.raises(ValueError, match=r"already(?s:.*)opti\.named"):
        BentWing(opti.variable(init_guess=3.0), 10.0)  # Twice without a scope of its own

    # `analyze()` names the bound that keeps an analysis from a solution, and an unknown that no equation determines
    slow = asb.Opti()
    with slow.named("slow"):
        BentWing(slow.variable(init_guess=3.0), 2.0)  # More than 15 degrees
    with pytest.raises(asb.Opti.SolveError) as error:
        slow.analyze()
    assert re.search(r"bounds(?s:.*)slow/alpha_deg \(upper bound\) at test_common\.py:\d+", "\n".join(error.value.__notes__))

    class Loose(asb.ImplicitAnalysis):
        @asb.ImplicitAnalysis.initialize
        def __init__(self, x, *, opti: asb.Opti | None = None):
            self.y = self.opti.variable(init_guess=1.0, name="y")
            self.loose = self.opti.variable(init_guess=0.0, name="loose")  # In no equation
            self.opti.subject_to(self.y == 2 * x)

    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    opti.minimize((Loose(x).loose - 7) ** 2 + x**2)
    with pytest.raises(ValueError, match=r"2 elements, but their equations 1 element(?s:.*)In no equation: loose \(test_common"):
        opti.analyze()  # It came back at 7, wherever the objective pulled it


def test_substitute_solution_deprecation_warning_points_at_caller():
    """
    substitute_solution's DeprecationWarning should carry stacklevel=2, so
    that it is attributed to the calling code (this file), not to
    aerosandbox/common.py.
    """
    mp = asb.MassProperties(mass=1.0)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        mp.substitute_solution(sol=lambda x: x)  # ty: ignore[invalid-argument-type]  # A stand-in for a solution

    deprecations = [wi for wi in w if issubclass(wi.category, DeprecationWarning)]
    assert len(deprecations) == 1
    assert deprecations[0].filename == __file__


@pytest.mark.filterwarnings(r"ignore:`x.substitute_solution\(sol\)` is deprecated:DeprecationWarning")
def test_substitute_solution():
    """The older way to write `sol(wing)` changes the object itself, unless `inplace=False`."""
    opti = asb.Opti()
    chord = opti.variable(init_guess=1)
    opti.minimize((chord - 2) ** 2)
    sol = opti.solve(verbose=False)
    wing = asb.Wing(
        name="Wing",
        xsecs=[asb.WingXSec(chord=chord, airfoil=asb.Airfoil("naca0012"))],
        analysis_specific_options={"a": {"b": (chord, None)}},
    )
    solved = wing.copy().substitute_solution(sol, inplace=False)
    assert np.is_symbolic(wing.xsecs[0].chord)
    assert wing.substitute_solution(sol) is None
    for result in (solved, wing):
        assert result.name == "Wing"
        assert result.xsecs[0].chord == pytest.approx(2)
        assert result.analysis_specific_options["a"]["b"] == (pytest.approx(2), None)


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


@pytest.mark.parametrize(
    "cls, options, valid",
    [
        (asb.Airplane, {"S_ref": 1.0}, "s_ref"),
        (
            asb.WingXSec,
            {"tw_dihedral": 1.0, "airfoil": asb.Airfoil("sd7037")},
            "twist_deg",
        ),
        (asb.ControlSurface, {"angle": 1.0}, "deflection_deg"),
        (asb.Fuselage, {"length": 1.0}, "xsecs"),
        (asb.FuselageXSec, {"x_c": 1.0}, "xyz_c"),
        (asb.Propulsor, {"diameter": 1.0}, "radius"),
        (asb.KulfanAirfoil, {"name": "sd7037", "thickness": 0.1}, "TE_thickness"),
        (asb.OperatingPoint, {"airspeed": 1.0}, "velocity"),
        (asb.Wing, {"symetric": True}, "symmetric"),
        (asb.Airfoil, {"cordinates": None}, "coordinates"),
    ],
)
def test_unexpected_argument_names_the_valid_ones(cls, options, valid):
    wrong = next(name for name in options if name not in ("name", "airfoil"))
    with pytest.raises(
        TypeError, match=rf"'{wrong}'.* Its arguments are: .*\b{valid}\b"
    ):
        cls(**options)


def test_subclass_with_more_arguments():
    """A subclass can pass arguments on, and unexpected ones still raise the error."""

    class MyFuselage(asb.Fuselage):
        def __init__(self, my_argument, **kwargs):
            super().__init__(**kwargs)
            self.my_argument = my_argument

    assert MyFuselage(my_argument=1, name="Mine").copy().my_argument == 1
    with pytest.raises(TypeError, match="Its arguments are: name, xsecs"):
        MyFuselage(my_argument=1, nam="Mine")


def test_old_names_of_angles_raise_errors_that_name_the_new_ones():
    """AeroSandbox 5.0 names each angle in degrees with `_deg`. One case for each kind of name."""
    from aerosandbox.library import power_solar

    airfoil = asb.Airfoil("naca0012")
    op_point = asb.OperatingPoint(velocity=10, alpha_deg=5)
    xsec = asb.WingXSec(chord=1, twist_deg=2, airfoil=airfoil)
    trim = _trim()
    for error, old, new, f in [
        (TypeError, "alpha", "alpha_deg", lambda: asb.OperatingPoint(alpha=5)),  # ty: ignore[unknown-argument]  # The 4.6 call, on purpose
        (TypeError, "twist_angle", "twist_deg", lambda: asb.WingXSec(twist_angle=5)),
        (
            TypeError,
            "latitude",
            "latitude_deg",
            lambda: power_solar.solar_flux(latitude=40, day_of_year=1, time=0),  # ty: ignore[missing-argument]  # The 4.6 call, on purpose
        ),
        (
            TypeError,
            "alpha",
            "alpha_deg",
            lambda: airfoil.get_aero_from_neuralfoil(alpha=5, Re=1e6),  # ty: ignore[unknown-argument, missing-argument]  # The 4.6 call, on purpose
        ),
        (AttributeError, "alpha", "alpha_deg", lambda: op_point.alpha),
        (AttributeError, "twist", "twist_deg", lambda: setattr(xsec, "twist", 3)),
        (AttributeError, "deflections", "deflections_deg", lambda: setattr(trim, "deflections", {})),  # Stored, no argument
        (AttributeError, "TE_angle", "TE_angle_deg", lambda: airfoil.TE_angle()),
        (KeyError, "alpha", "alpha_deg", lambda: op_point.state.get("alpha")),
        (
            ImportError,
            "solar_elevation_angle",
            "solar_elevation_angle_deg",
            lambda: power_solar.solar_elevation_angle,
        ),
    ]:
        with pytest.raises(error, match=f"`{old}` is now `{new}`"):
            f()
    assert "twist" not in vars(xsec)

    # Only where AeroSandbox's classes had them: a user's own class may use the old names for anything
    class Condition(asb.ImplicitAnalysis):
        @asb.ImplicitAnalysis.initialize
        def __init__(self, alpha_deg: float):
            self.alpha_deg = alpha_deg
            self.alpha = np.radians(alpha_deg)  # After `alpha_deg`, which raised

    assert Condition(5.0).alpha == pytest.approx(np.radians(5.0))

    class MyPoint(asb.OperatingPoint):
        pass

    with pytest.raises(AttributeError, match="`alpha` is now `alpha_deg`"):
        MyPoint(velocity=10).alpha

    # Angles in degrees, and the arguments after them, are given by name only
    with pytest.raises(TypeError, match="give `alpha_deg`, `beta_deg`, `p`, `q`, `r` by name"):
        asb.OperatingPoint(asb.Atmosphere(altitude=0), 10, 5)  # ty: ignore[too-many-positional-arguments]  # The 4.6 call, on purpose
    with pytest.raises(TypeError, match="give `alpha_deg`, `Re`, `mach`"):
        airfoil.get_aero_from_neuralfoil(5, 1e6)  # ty: ignore[too-many-positional-arguments, missing-argument]  # The 4.6 call, on purpose
    with pytest.raises(TypeError, match="`alpha` is now `alpha_deg`"):
        asb.XFoil(airfoil=airfoil, xfoil_command="none").alpha(alpha=5)  # ty: ignore[unknown-argument, missing-argument]  # The 4.6 call, on purpose

    # A method that overrides one of AeroSandbox's by an old name would get the new one in its `**kwargs`
    with pytest.raises(
        TypeError,
        match="MyAirfoil.get_aero_from_neuralfoil.*`alpha` is now `alpha_deg`",
    ):

        class MyAirfoil(asb.Airfoil):
            def get_aero_from_neuralfoil(self, alpha=0, **kwargs):
                return super().get_aero_from_neuralfoil(alpha_deg=alpha, **kwargs)

    # A property that fails inside shows its own error, not that it does not exist
    class Failing(asb.Airfoil):
        @property
        def area_ratio(self):
            return self.no_such_attribute

    with pytest.raises(AttributeError, match="no_such_attribute"):
        Failing("naca0012").area_ratio
    with pytest.raises(
        AttributeError, match="'Failing' object has no attribute '__array_interface__'"
    ):
        Failing("naca0012").__array_interface__


def test_errors_of_scripts_for_version_4_name_the_guide(tmp_path):
    """
    An error that a script for AeroSandbox 4 is likely to meet ends with a note that names the guide to version 5, which
    the package holds; one of daily work does not. Each warning about an old name has the guide's address.
    """
    import numpy as onp

    from aerosandbox import _renamed
    from aerosandbox.library import power_solar

    assert _renamed.GUIDE.is_file()
    op_point = asb.OperatingPoint(velocity=10, alpha_deg=5)
    airplane = asb.Airplane(wings=[asb.Wing(xsecs=[asb.WingXSec(chord=1), asb.WingXSec([0, 1, 0], chord=1)])])
    opti = asb.Opti()
    x = opti.variable(init_guess=np.ones(3))
    table = opti.variable(init_guess=np.ones((3, 2)))
    opti.minimize(np.sum(x**2) + np.sum(table**2))
    sol = opti.solve(verbose=False)
    (tmp_path / "old.asb").write_bytes(b"\x80\x04old")  # Such as a pickle of version 4.2
    for error, f in [
        (TypeError, lambda: asb.OperatingPoint(alpha=5)),  # ty: ignore[unknown-argument]  # The 4.6 call, on purpose
        (TypeError, lambda: asb.OperatingPoint(asb.Atmosphere(altitude=0), 10, 5)),  # ty: ignore[too-many-positional-arguments]
        (TypeError, lambda: asb.Wing(nam="Wing")),
        (TypeError, lambda: opti.solve(None, 1000)),  # ty: ignore[too-many-positional-arguments]
        (AttributeError, lambda: op_point.alpha),
        (AttributeError, lambda: setattr(airplane.wings[0], "name", "Tail")),
        (KeyError, lambda: common._Results(CD_induced=0)["CDi"]),
        (ImportError, lambda: power_solar.solar_elevation_angle),
        (AttributeError, lambda: opti.solver),
        (AttributeError, lambda: sol.value_variables),  # ty: ignore[missing-attribute]
        (AttributeError, lambda: x.numel),  # ty: ignore[missing-attribute]
        (IndexError, lambda: x[:, 0]),
        (ValueError, lambda: np.reshape(x, (-1, 1)) * x),
        (ValueError, lambda: table * x),
        (TypeError, lambda: onp.asarray(x)),  # Plain NumPy
        (ValueError, lambda: asb.load(tmp_path / "old.asb")),
    ]:
        with pytest.raises(error) as info:
            f()
        assert getattr(info.value, "__notes__", None) == [_renamed._GUIDE_NOTE], f"No note on: {info.value!r}"

    # Errors of daily work have no note
    for error, f in [
        (KeyError, lambda: common._Results(CL=0)["CX"]),
        (AttributeError, lambda: x._private),  # ty: ignore[missing-attribute]
        (TypeError, lambda: opti.variable(name=3)),  # ty: ignore[invalid-argument-type]
    ]:
        with pytest.raises(error) as info:
            f()
        assert not getattr(info.value, "__notes__", None)

    # Each warning about an old name has the address: the first one used to have it alone, also where it was silenced
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        asb.Opti(variable_categories_to_freeze=[])
    with pytest.warns(DeprecationWarning) as record:
        asb.Opti(variable_categories_to_freeze=[])
        np.is_casadi_type(1.0)
    assert [f"{_renamed.GUIDE} ({_renamed.GUIDE_ADDRESS})" in str(w.message) for w in record] == [True, True]


def test_each_new_name_of_an_angle_is_in_the_library():
    """Each new name in the table of old names is an argument, attribute, field, function, or key in AeroSandbox."""
    from aerosandbox._renamed import RENAMED

    names = set()
    for path in Path(asb.__file__).parent.rglob("*.py"):
        if "test" in path.name or path.name == "_renamed.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.arg):
                names.add(node.arg)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.AnnAssign):  # Fields of data classes
                names.add(ast.unparse(node.target))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                names.add(node.value)
    assert set(RENAMED.values()) <= names
    assert set(RENAMED.values()).isdisjoint(RENAMED)


def test_files_and_pickles_of_version_4_have_the_new_names(tmp_path):
    """Files and pickles of AeroSandbox 4 (here, 4.5.0) name angles in degrees without `_deg`."""
    file = tmp_path / "v4.5.0.asb"
    file.write_text(
        """{
 "format": "AeroSandbox",
 "format_version": 1,
 "asb_version": "4.3.1",
 "python_version": "3.13.18",
 "object": {
  "$object": "AeroBuildup",
  "airplane": {
   "$object": "Airplane",
   "name": "Old",
   "wings": [
    {
     "$object": "Wing",
     "name": "Tail",
     "xsecs": [
      {
       "$object": "WingXSec",
       "xyz_le": {"$array": [0, 0, 0], "dtype": "int64", "shape": [3]},
       "chord": 0.5,
       "twist": 3,
       "airfoil": {"$object": "KulfanAirfoil", "name": "naca0010", "N1": 0.5, "N2": 1.0},
       "control_surfaces": [
        {
         "$object": "ControlSurface",
         "name": "Elevator",
         "symmetric": true,
         "deflection": 5,
         "hinge_point": 0.75,
         "trailing_edge": true,
         "analysis_specific_options": {}
        }
       ],
       "analysis_specific_options": {}
      }
     ],
     "symmetric": true
    }
   ]
  },
  "op_point": {
   "$object": "OperatingPoint",
   "velocity": 20,
   "alpha": 4,
   "beta": 1,
   "p": 0.0,
   "q": 0.0,
   "r": 0.0
  },
  "model_size": "xsmall"
 }
}
"""
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # The version of AeroSandbox differs
        analysis = asb.load(file, verbose=False)
    xsec = analysis.airplane.wings[0].xsecs[0]
    assert xsec.twist_deg == 3 and xsec.control_surfaces[0].deflection_deg == 5
    assert (analysis.op_point.alpha_deg, analysis.op_point.beta_deg) == (4, 1)
    assert "twist" not in vars(xsec) and "alpha" not in vars(analysis.op_point)

    # `pickle.dumps(asb.ControlSurface(name="Elevator", deflection=5.0), protocol=4)` in AeroSandbox 4.5.0
    surface = pickle.loads(
        b"\x80\x04\x95\xb3\x00\x00\x00\x00\x00\x00\x00\x8c\x19aerosandbox.geometry.wing\x94\x8c\x0eControlSurface"
        b"\x94\x93\x94)\x81\x94}\x94(\x8c\x04name\x94\x8c\x08Elevator\x94\x8c\tsymmetric\x94\x88\x8c\ndeflection\x94"
        b"G@\x14\x00\x00\x00\x00\x00\x00\x8c\x0bhinge_point\x94G?\xe8\x00\x00\x00\x00\x00\x00\x8c\rtrailing_edge\x94"
        b"\x88\x8c\x19analysis_specific_options\x94}\x94ub."
    )
    assert surface.deflection_deg == 5 and "deflection" not in vars(surface)


def test_files_of_version_4_6_with_attributes_of_other_names(tmp_path):
    """
    Files of AeroSandbox 4.6.2 (and of 5.0 before the renames) load with the attributes of each class's table
    `_old_names`: old names of the same values, and lists that became arrays, which the class keeps privately.
    """
    from aerosandbox.structures.tube_spar_bending import TubeSparBendingStructure

    # `beam.save()` of `sol(TubeSparBendingStructure(opti=opti, length=1.0, diameter_function=0.05,
    # wall_thickness_function=1e-3, bending_point_forces={0.5: -10.0}, bending_distributed_force_function=5.0,
    # points_per_point_load=5))`, and of `asb.AeroBuildup(...).run()["wing_aero_components"][0]` of a wing with two
    # cross-sections, in AeroSandbox 4.6.2; only spaces and line breaks differ
    files = {
        "beam": """
{
 "format": "AeroSandbox",
 "format_version": 1,
 "asb_version": "4.6.2",
 "python_version": "3.14.10",
 "object": {
  "$object": "TubeSparBendingStructure",
  "_opti": null,
  "_opti_provided": true,
  "length": 1.0,
  "diameter_function": 0.05,
  "wall_thickness_function": 0.001,
  "bending_point_forces": {"$dict": [[0.5, -10.0]]},
  "bending_distributed_force_function": 5.0,
  "points_per_point_load": 5,
  "elastic_modulus_function": 175000000000.0,
  "assume_thin_tube": true,
  "EI_guess": 18.75,
  "y": {"$array": [0.0, 0.25, 0.5, 0.75, 1.0], "dtype": "float64", "shape": [5]},
  "diameter": {"$array": [0.05, 0.05, 0.05, 0.05, 0.05], "dtype": "float64", "shape": [5]},
  "wall_thickness": {"$array": [0.001, 0.001, 0.001, 0.001, 0.001], "dtype": "float64", "shape": [5]},
  "distributed_force": {"$array": [5.0, 5.0, 5.0, 5.0, 5.0], "dtype": "float64", "shape": [5]},
  "elastic_modulus": {"$array": [175000000000.0, 175000000000.0, 175000000000.0, 175000000000.0, 175000000000.0],
   "dtype": "float64", "shape": [5]
 },
  "I": {"$array": [4.908738521234053e-08, 4.908738521234053e-08, 4.908738521234053e-08, 4.908738521234053e-08,
   4.908738521234053e-08], "dtype": "float64", "shape": [5]
 },
  "u": {"$array": [0.0, -6.536720876988554e-06, -2.0462778397529384e-05, -3.3820425407027724e-05,
   -4.5472840883398625e-05], "dtype": "float64", "shape": [5]
 },
  "du": {"$array": [0.0, -5.229376701590844e-05, -5.9114693148418196e-05, -4.774648292756856e-05,
   -4.5472840883398625e-05], "dtype": "float64", "shape": [5]
 },
  "ddu": {"$array": [-0.0002910261816537513, -0.0001273239544735162, 7.275654541343786e-05, 1.8189136353359462e-05,
   0.0], "dtype": "float64", "shape": [5]
 },
  "dEIddu": {"$array": [4.999999999999998, 6.249999999999999, -2.5, -1.25, 0.0], "dtype": "float64", "shape": [5]
 },
  "bending_moment": {"$array": [2.4999999999999987, 1.0937499999999993, -0.625, -0.15624999999999997, -0.0],
   "dtype": "float64", "shape": [5]
 },
  "shear_force": {"$array": [-4.999999999999998, -6.249999999999999, 2.5, 1.25, -0.0], "dtype": "float64",
   "shape": [5]
 },
  "stress_axial": {"$array": [-1298704.3356298653, -568183.146838066, 324676.08390746644, 81169.02097686661, 0.0],
   "dtype": "float64", "shape": [5]
 }
}
}
""",
        "wing_results": """
{
 "format": "AeroSandbox",
 "format_version": 1,
 "asb_version": "4.6.2",
 "python_version": "3.14.10",
 "object": {
  "$object": "AeroBuildup.AeroComponentResults",
  "s_ref": {"$scalar": 0.2, "dtype": "float64"},
  "c_ref": {"$scalar": 0.20000000000000004, "dtype": "float64"},
  "b_ref": {"$scalar": 1.0, "dtype": "float64"},
  "op_point": {"$object": "OperatingPoint", "atmosphere": {"$object": "Atmosphere", "altitude": 0,
   "method": "differentiable", "temperature_deviation": 0.0, "_valid_altitude_range": {"$tuple": [-5000, 80000]}},
   "velocity": 10, "alpha_deg": 3, "beta_deg": 0.0, "p": 0.0, "q": 0.0, "r": 0.0
 },
  "F_g": [{"$scalar": -0.05251752780469046, "dtype": "float64"}, {"$scalar": 0.0, "dtype": "float64"},
   {"$scalar": 4.075946384683871, "dtype": "float64"}
 ],
  "M_g": [{"$scalar": 0.0, "dtype": "float64"}, {"$scalar": -0.23313638704919482, "dtype": "float64"},
   {"$scalar": 0.0, "dtype": "float64"}
 ],
  "span_effective": {"$scalar": 0.9999995947159682, "dtype": "float64"},
  "oswalds_efficiency": {"$scalar": 0.962076647143956, "dtype": "float64"},
  "sectional_loads": [{"$tuple": [[{"$scalar": -0.013129381951172615, "dtype": "float64"}, {"$scalar": 0.0,
   "dtype": "float64"}, {"$scalar": 1.0189865961709677, "dtype": "float64"}], [{"$scalar": 0.0442778710450128,
   "dtype": "float64"}, {"$scalar": 0.10566243270259354, "dtype": "float64"}, {"$scalar": 0.0,
   "dtype": "float64"}]]}, {"$tuple": [[{"$scalar": -0.013129381951172615, "dtype": "float64"}, {"$scalar": 0.0,
   "dtype": "float64"}, {"$scalar": 1.0189865961709677, "dtype": "float64"}], [{"$scalar": 0.0442778710450128,
   "dtype": "float64"}, {"$scalar": -0.10566243270259354, "dtype": "float64"}, {"$scalar": 0.0,
   "dtype": "float64"}]]}, {"$tuple": [[{"$scalar": -0.013129381951172615, "dtype": "float64"}, {"$scalar": 0.0,
   "dtype": "float64"}, {"$scalar": 1.0189865961709677, "dtype": "float64"}], [{"$scalar": 0.0442778710450128,
   "dtype": "float64"}, {"$scalar": 0.39433756729740643, "dtype": "float64"}, {"$scalar": 0.0,
   "dtype": "float64"}]]}, {"$tuple": [[{"$scalar": -0.013129381951172615, "dtype": "float64"}, {"$scalar": 0.0,
   "dtype": "float64"}, {"$scalar": 1.0189865961709677, "dtype": "float64"}], [{"$scalar": 0.0442778710450128,
   "dtype": "float64"}, {"$scalar": -0.39433756729740643, "dtype": "float64"}, {"$scalar": 0.0,
   "dtype": "float64"}]]}
 ],
  "sectional_circulations": [{"$scalar": 0.33249892273656156, "dtype": "float64"}, {"$scalar": 0.33249892273656156,
   "dtype": "float64"}, {"$scalar": 0.33249892273656156, "dtype": "float64"}, {"$scalar": 0.33249892273656156,
   "dtype": "float64"}
 ],
  "sectional_alphas_zero_lift_deg": [{"$scalar": -0.0, "dtype": "float64"}, {"$scalar": -0.0, "dtype": "float64"},
   {"$scalar": -0.0, "dtype": "float64"}, {"$scalar": -0.0, "dtype": "float64"}
 ],
  "D_wave": {"$scalar": 1.9860915364155205e-10, "dtype": "float64"},
  "analysis_confidence": {"$scalar": 0.9544360508329601, "dtype": "float64"},
  "sectional_analysis_confidences": [{"$scalar": 0.9644360508329601, "dtype": "float64"},
   {"$scalar": 0.9644360508329601, "dtype": "float64"}, {"$scalar": 0.9644360508329601, "dtype": "float64"},
   {"$scalar": 0.9644360508329601, "dtype": "float64"}
 ],
  "sectional_D_induced": [{"$scalar": 0.022404100882293096, "dtype": "float64"}, {"$scalar": 0.022404100882293096,
   "dtype": "float64"}, {"$scalar": 0.022404100882293096, "dtype": "float64"}, {"$scalar": 0.022404100882293096,
   "dtype": "float64"}
 ]
}
}
""",
    }
    loaded = {}
    for name, text in files.items():
        (tmp_path / f"{name}.asb").write_text(text)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # The version of AeroSandbox differs
            loaded[name] = asb.load(tmp_path / f"{name}.asb", verbose=False)

    beam = loaded["beam"]
    assert isinstance(beam, TubeSparBendingStructure)
    assert (beam.point_forces, beam.force_per_length, beam.n_points) == ({0.5: -10.0}, 5.0, 5)
    assert beam.total_force() == pytest.approx(-5.0)
    assert vars(beam).keys().isdisjoint(TubeSparBendingStructure._old_names)
    with pytest.warns(DeprecationWarning, match="`points_per_point_load` is now `n_points`"):
        assert beam.points_per_point_load == 5
    with pytest.warns(DeprecationWarning, match="`bending_point_forces` is now `point_forces`"):
        beam.bending_point_forces = {1.0: -1.0}
    assert beam.point_forces == {1.0: -1.0}

    wing = loaded["wing_results"]
    assert np.shape(wing.strip_positions) == (4, 3) and np.shape(wing.strip_D_induced) == (4,)
    assert wing.strip_D_induced == pytest.approx([0.022404100882293096] * 4)
    with pytest.raises(AttributeError, match="`sectional_D_induced` is now `strip_D_induced`, an array"):
        wing.sectional_D_induced
    with pytest.raises(AttributeError, match="`sectional_alphas_zero_lift` is now private"):
        wing.sectional_alphas_zero_lift  # Its name before 4.6
    # Files of this version hold the same, and so do pickles of earlier versions
    wing.save(tmp_path / "again.asb", verbose=False)
    assert np.all(asb.load(tmp_path / "again.asb", verbose=False).strip_positions == wing.strip_positions)
    old = type(wing).__new__(type(wing))
    state = {k: v for k, v in vars(wing).items() if k != "_sectional_D_induced"}
    old.__setstate__({**state, "sectional_D_induced": [1.0, 2.0]})
    assert old.strip_D_induced == pytest.approx([1.0, 2.0])
