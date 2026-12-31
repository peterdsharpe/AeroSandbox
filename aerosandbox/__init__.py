"""AeroSandbox: a Python package for design optimization of engineered systems such as aircraft."""

from pathlib import Path

# Named here for type checkers, which would else take `asb.numpy` from `__getattr__()` below (loaded anyway, by all else)
from aerosandbox import numpy as numpy
from aerosandbox.common import (
    AeroSandboxFutureWarning,
    AeroSandboxObject,
    ExplicitAnalysis,
    ImplicitAnalysis,
    load,
)
from aerosandbox.optimization import Opti, OptiSol, load_records
from aerosandbox.modeling import (
    FittedModel,
    InterpolatedModel,
    UnstructuredInterpolatedModel,
    black_box,
    declare_domain,
)
from aerosandbox.geometry import (
    reflect_over_XZ_plane,
    Airfoil,
    KulfanAirfoil,
    airfoil_names,
    find_airfoils,
    Wing,
    WingXSec,
    ControlSurface,
    Fuselage,
    FuselageXSec,
    Airplane,
    Propulsor,
    Frame,
    On,
    Group,
    Volume,
    Box,
    Cylinder,
    Ellipsoid,
    Mesh,
    SparBox,
    Extrusion,
    Sweep,
    BRep,
    FormedSheet,
    Polygon,
)
from aerosandbox.atmosphere import Atmosphere, UniformFluid
from aerosandbox.weights import (
    MassProperties,
    mass_properties_from_radius_of_gyration,
    mass_properties_of_ellipsoid,
    mass_properties_of_sphere,
    mass_properties_of_rectangular_prism,
    mass_properties_of_cube,
    mass_properties_of_rod,
)
from aerosandbox.performance import OperatingPoint, Mission
from aerosandbox.propulsion import (
    Propeller,
    PropellerXSec,
    BladeElementMomentum,
    RotorNoise,
    PropellerSlipstream,
)
from aerosandbox.dynamics import (
    DynamicsPointMass1DHorizontal,
    DynamicsPointMass1DVertical,
    DynamicsPointMass2DCartesian,
    DynamicsPointMass2DSpeedGamma,
    DynamicsPointMass3DCartesian,
    DynamicsPointMass3DSpeedGammaTrack,
    DynamicsRigidBody2DBody,
    DynamicsRigidBody3DBodyEuler,
    DynamicsRigidBody3DBodyQuaternion,
    get_characteristic_polynomials,
    get_linearized_dynamics,
    get_modes,
    Trim,
)
from aerosandbox.aerodynamics import (
    AirfoilInviscid,
    XFoil,
    MSES,
    VortexLatticeMethod,
    LiftingLine,
    NonlinearLiftingLine,
    AeroBuildup,
    AVL,
)
from aerosandbox.structures.aeroelasticity import AeroelasticAnalysis

_asb_root = Path(__file__).parent

__version__: str  # Found by `__getattr__()` when first asked for


def __getattr__(name: str):
    if name == "__version__":  # `importlib.metadata` is slow to load
        global __version__
        try:
            from importlib.metadata import version

            __version__ = version("AeroSandbox")
        except Exception:
            __version__ = "unknown"
        return __version__
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def docs():
    """
    Open the AeroSandbox documentation in a web browser.
    """
    import webbrowser

    webbrowser.open_new("https://peterdsharpe.github.io/AeroSandbox/")


def run_tests():
    """
    Run all of the AeroSandbox internal unit tests on this computer.
    """
    from importlib.util import find_spec

    try:
        import pytest
    except ModuleNotFoundError:
        raise ModuleNotFoundError(
            "Please install `pytest` (`pip install pytest`) to run AeroSandbox unit tests."
        )

    parallel = ["-n", "auto"] if find_spec("xdist") else []
    pytest.main([str(_asb_root), *parallel])
