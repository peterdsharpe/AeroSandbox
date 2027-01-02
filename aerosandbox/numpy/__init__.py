"""NumPy, plus functions for engineering, for the arrays of several libraries.

Import this as ``np`` in place of NumPy. Its functions are NumPy's own. With arrays of
PyTorch or JAX, they call the functions of that library, so that a model written with
them works for all three. With the unknowns of an ``asb.Opti``, they record the formula
for the optimizer.

Some functions are only here:

- smooth ones for optimization, such as ``softmax()`` and ``blend()``
- derivatives and integrals of sampled functions, such as ``integrate_discrete_intervals()``
- others for engineering, such as ``cosspace()``, ``sind()`` and ``rotation_matrix_3D()``

Examples
--------
>>> import aerosandbox.numpy as np
>>> print(np.sum(np.array([1, 2, 3])))  # As in NumPy
6

>>> import torch
>>> np.sum(torch.tensor([1.0, 2.0, 3.0]))
Array(6.)

>>> import aerosandbox as asb
>>> opti = asb.Opti()
>>> x = opti.variable(init_guess=[1, 2, 3])
>>> np.sum(x)
<unsolved sum, shape (), initially 6.>
"""
### Import everything from NumPy

from typing import TYPE_CHECKING as _TYPE_CHECKING

import numpy as _onp
from aerosandbox.numpy import _dispatch

# Loaded before NumPy's names, so that `np.array` and `np.spacing` are NumPy's functions, not these modules of ours
from aerosandbox.numpy import array as _array, spacing as _spacing  # noqa: F401

if _TYPE_CHECKING:
    from numpy import *

# All but `typing`, which is ours (loaded above, with the types of AeroSandbox)
globals().update({k: getattr(_dispatch.numpy, k) for k in _dispatch.numpy.__all__ if k != "typing"})


def __getattr__(name: str):
    if name in _dispatch.LAZY_NAMES:
        value = globals()[name] = getattr(_onp, name)  # Once
        return value
    if (
        name == "__all__"
    ):  # Only for `from aerosandbox.numpy import *`, which brings these names, too
        import scipy.integrate

        names = {*__dir__(), *scipy.integrate.__all__}
        return [k for k in names if not k.startswith("_")]
    if not name.startswith("_"):  # Such as `np.odeint`: the names of `scipy.integrate`, not all that our `integrate` imports
        import scipy.integrate

        if name in scipy.integrate.__all__:
            return getattr(scipy.integrate, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_dispatch.LAZY_NAMES})


### Export type aliases for arrays of any library, and concrete (NumPy-only) ones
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

### Add functions that NumPy does not have, or that take more arguments than NumPy's
from aerosandbox.numpy._dispatch import (
    adopt,
    change_precision,
    get_value,
    gradient_of,
    hold_at,
    is_casadi_type,
    is_number,
    is_symbolic,
    known_value,
    library_of,
    needs_derivatives,
    stop_derivatives,
)
from aerosandbox.numpy.array import *
from aerosandbox.numpy.calculus import *
from aerosandbox.numpy.finite_difference_operators import *
from aerosandbox.numpy.integrate import cumulative_trapezoid, quad, solve_ivp
from aerosandbox.numpy.integrate_discrete import (
    integrate_discrete_intervals,
    integrate_discrete_squared_curvature,
)
from aerosandbox.numpy.interpolate import (
    interpn,
    interpolate_cubic,
    is_data_structured,
)
import aerosandbox.numpy.linalg as linalg
from aerosandbox.numpy.rotations import *
from aerosandbox.numpy.spacing import *
from aerosandbox.numpy.surrogate_model_tools import *
from aerosandbox.numpy.trig import *

# The version of the array API standard that this module follows, which the standard asks for
__array_api_version__ = "2023.12"
