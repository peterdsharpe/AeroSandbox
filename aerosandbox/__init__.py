"""
AeroSandbox: a Python package for design optimization of engineered systems such as aircraft.

For a script written for AeroSandbox 4, see MIGRATING_TO_V5.md in this folder: the guide to version 5.
"""

from pathlib import Path

# Named here for type checkers, which would else take `asb.numpy` from `__getattr__()` below (loaded anyway, by all else)
from aerosandbox import numpy as numpy
from aerosandbox.common import (
    AeroSandboxFutureWarning as AeroSandboxFutureWarning,
    AeroSandboxObject as AeroSandboxObject,
    ExplicitAnalysis as ExplicitAnalysis,
    ImplicitAnalysis as ImplicitAnalysis,
    load as load,
)
from aerosandbox.optimization import Opti as Opti, OptiSol as OptiSol, load_records as load_records
from aerosandbox.modeling import (
    FittedModel as FittedModel,
    InterpolatedModel as InterpolatedModel,
    UnstructuredInterpolatedModel as UnstructuredInterpolatedModel,
    black_box as black_box,
    declare_domain as declare_domain,
)
from aerosandbox.geometry import (
    reflect_over_XZ_plane as reflect_over_XZ_plane,
    Airfoil as Airfoil,
    KulfanAirfoil as KulfanAirfoil,
    airfoil_names as airfoil_names,
    find_airfoils as find_airfoils,
    Wing as Wing,
    WingXSec as WingXSec,
    ControlSurface as ControlSurface,
    Fuselage as Fuselage,
    FuselageXSec as FuselageXSec,
    Airplane as Airplane,
    Propulsor as Propulsor,
    Frame as Frame,
    On as On,
    Group as Group,
    Volume as Volume,
    Box as Box,
    Cylinder as Cylinder,
    Ellipsoid as Ellipsoid,
    Mesh as Mesh,
    SparBox as SparBox,
    Extrusion as Extrusion,
    Sweep as Sweep,
    BRep as BRep,
    FormedSheet as FormedSheet,
    Polygon as Polygon,
)
from aerosandbox.atmosphere import Atmosphere as Atmosphere, UniformFluid as UniformFluid
from aerosandbox.weights import (
    MassProperties as MassProperties,
    mass_properties_from_radius_of_gyration as mass_properties_from_radius_of_gyration,
    mass_properties_of_ellipsoid as mass_properties_of_ellipsoid,
    mass_properties_of_sphere as mass_properties_of_sphere,
    mass_properties_of_rectangular_prism as mass_properties_of_rectangular_prism,
    mass_properties_of_cube as mass_properties_of_cube,
    mass_properties_of_rod as mass_properties_of_rod,
)
from aerosandbox.performance import OperatingPoint as OperatingPoint, Mission as Mission
from aerosandbox.propulsion import (
    Propeller as Propeller,
    PropellerXSec as PropellerXSec,
    BladeElementMomentum as BladeElementMomentum,
    RotorNoise as RotorNoise,
    PropellerSlipstream as PropellerSlipstream,
)
from aerosandbox.dynamics import (
    added_mass as added_mass,
    DynamicsPointMass1DHorizontal as DynamicsPointMass1DHorizontal,
    DynamicsPointMass1DVertical as DynamicsPointMass1DVertical,
    DynamicsPointMass2DCartesian as DynamicsPointMass2DCartesian,
    DynamicsPointMass2DSpeedGamma as DynamicsPointMass2DSpeedGamma,
    DynamicsPointMass3DCartesian as DynamicsPointMass3DCartesian,
    DynamicsPointMass3DSpeedGammaTrack as DynamicsPointMass3DSpeedGammaTrack,
    DynamicsRigidBody2DBody as DynamicsRigidBody2DBody,
    DynamicsRigidBody3DBodyEuler as DynamicsRigidBody3DBodyEuler,
    DynamicsRigidBody3DBodyQuaternion as DynamicsRigidBody3DBodyQuaternion,
    get_characteristic_polynomials as get_characteristic_polynomials,
    get_linearized_dynamics as get_linearized_dynamics,
    get_modes as get_modes,
    LinearizedFlight as LinearizedFlight,
    Trim as Trim,
)
from aerosandbox.aerodynamics import (
    AirfoilInviscid as AirfoilInviscid,
    XFoil as XFoil,
    MSES as MSES,
    VortexLatticeMethod as VortexLatticeMethod,
    LiftingLine as LiftingLine,
    NonlinearLiftingLine as NonlinearLiftingLine,
    AeroBuildup as AeroBuildup,
    AVL as AVL,
)
from aerosandbox.structures.aeroelasticity import AeroelasticAnalysis as AeroelasticAnalysis
from aerosandbox.design_review import review as review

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
