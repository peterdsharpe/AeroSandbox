"""AeroSandbox NumPy-like interface with CasADi backend support.

This module provides a NumPy-compatible API that automatically dispatches to
either NumPy or CasADi backends at runtime based on input types. This allows
the same code to work for both numerical evaluation and symbolic optimization.

Key Features
------------
- All standard NumPy functions work with both NumPy arrays and CasADi symbols
- Type aliases for annotating hybrid (NumPy/CasADi) and concrete (NumPy-only) code
- Smooth optimization utilities (softmax, softmin, etc.)
- Numerical differentiation and integration

Examples
--------
>>> import aerosandbox.numpy as np
>>> x = np.array([1, 2, 3])  # NumPy array
>>> print(np.sum(x))  # A NumPy scalar
6
>>> # With CasADi optimization:
>>> import aerosandbox as asb
>>> opti = asb.Opti()
>>> x = opti.variable(init_guess=1)
>>> np.sin(x)  # Returns CasADi symbolic expression
"""
### Import everything from NumPy

import numpy as _onp
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
    from numpy import *

# These submodules are slow to load, so NumPy itself loads them only when they are used. `from numpy import *` would load
# them here, so this does the same without them.
_LAZY_NAMES = {"f2py", "testing"} & set(_onp.__all__)
globals().update({k: getattr(_onp, k) for k in _onp.__all__ if k not in _LAZY_NAMES})


# Modules that are gone in AeroSandbox 5.0. Importing one warns, so this module uses their contents from others.
_GONE_MODULES = {
    "determine_type",
    "logicals",
    "conditionals",
    "arithmetic_monadic",
    "arithmetic_dyadic",
    "linalg_top_level",
}


def __getattr__(name: str):
    if name in _LAZY_NAMES:
        return getattr(_onp, name)
    if (
        name in _GONE_MODULES
    ):  # Such as `np.logicals`, which warns at the user's line, not at that of `importlib`
        import importlib
        import warnings
        from aerosandbox import _version5

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", _version5.AeroSandboxFutureWarning)
            module = importlib.import_module(f"{__name__}.{name}")
        _version5.warn(module._MESSAGE)
        return module
    if (
        name == "__all__"
    ):  # Only for `from aerosandbox.numpy import *`, which brings these names, too
        names = {*__dir__(), *integrate._scipy.integrate.__all__}
        return [k for k in names if not k.startswith("_")]
    if not name.startswith("_") and hasattr(integrate, name):
        return getattr(integrate, name)  # Such as `np.odeint`, from `scipy.integrate`
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_NAMES})


### Keep the way CasADi has always handled NumPy functions
import casadi as _cas

if (
    hasattr(_cas.GlobalOptions, "getNumpyMode")  # CasADi 3.8 and later
    and _cas.GlobalOptions.getNumpyMode() == 0  # The default
):
    # This module relies on NumPy functions returning CasADi types for CasADi inputs. CasADi 3.8's default
    # mode (0) still does that, but with a FutureWarning; mode -1 does the same silently. Mode 1 breaks it.
    _cas.GlobalOptions.setNumpyMode(-1)

from aerosandbox.numpy import _casadi_repairs  # Changes CasADi's types

### Export type aliases for hybrid (NumPy/CasADi) and concrete (NumPy-only) types
from aerosandbox.numpy.typing import (
    Scalar,
    Vector,
    Array,
    Vectorizable,
    ConcreteScalar,
    ConcreteVector,
    ConcreteArray,
    ConcreteVectorizable,
    VectorLike,
    ArrayLike,
    PointLike,
    ConcreteArrayLike,
)

### Export type detection utilities
from aerosandbox.numpy._determine_type import (
    _is_symbolic,
    is_symbolic,
    is_casadi_type,
    is_iterable,
)

### Overwrite some functions
from aerosandbox.numpy.array import *
from aerosandbox.numpy._arithmetic_monadic import *
from aerosandbox.numpy._arithmetic_dyadic import *
from aerosandbox.numpy.calculus import *
from aerosandbox.numpy._conditionals import *
from aerosandbox.numpy.finite_difference_operators import *
from aerosandbox.numpy.integrate import (
    cumulative_trapezoid,
    quad,
    solve_ivp,
    trapezoid,
)
from aerosandbox.numpy.integrate_discrete import (
    integrate_discrete_intervals,
    integrate_discrete_squared_curvature,
)
from aerosandbox.numpy.interpolate import *
from aerosandbox.numpy._linalg_top_level import *
import aerosandbox.numpy.linalg as linalg
from aerosandbox.numpy.linalg import outer
from aerosandbox.numpy._logicals import *
from aerosandbox.numpy.rotations import *
from aerosandbox.numpy.spacing import *
from aerosandbox.numpy.surrogate_model_tools import *
from aerosandbox.numpy.trig import *

### Force-overwrite built-in Python functions.

from aerosandbox.numpy._arithmetic_monadic import (
    round,
)  # TODO check that min, max are properly imported
