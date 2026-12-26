"""Type aliases for AeroSandbox's numpy-like interface.

Design Philosophy
-----------------
AeroSandbox operates in two computational modes:

1. **Hybrid Mode**: Functions that work with the arrays of any library: NumPy, PyTorch,
   JAX, and the unknowns of an `asb.Opti`. Use "hybrid types" here.

2. **Concrete Mode**: Functions that require actual numeric values
   (external tools like XFoil/AVL, file I/O, plotting). Use "concrete types" here.

Type Naming Conventions
-----------------------
- Types WITHOUT prefix: Hybrid (any library)
  - `Scalar`, `Vector`, `Array`, `Vectorizable`

- Types WITH `Concrete` prefix: NumPy-only (for I/O, external tools)
  - `ConcreteScalar`, `ConcreteVector`, `ConcreteArray`

- Types WITH `Like` suffix: Permissive input types (accept sequences)
  - `ArrayLike`, `VectorLike`, `PointLike`

Type Hierarchy
--------------
Types are built progressively to ensure consistency::

    ConcreteScalar → Scalar (adds other arrays)
    ConcreteArray → Array (adds other arrays)
    ConcreteVectorizable → Vectorizable (adds other arrays)
    ConcreteArrayLike → ArrayLike (adds other arrays)

Type checkers only know NumPy's arrays and `Opti`'s unknowns here, so that nobody needs
PyTorch or JAX to import this.
"""

from typing import Sequence
import numpy as _onp
from aerosandbox.numpy._unsolved import Unsolved

# =============================================================================
# BUILDING BLOCKS (internal use)
# =============================================================================

_PythonScalar = int | float
"""Python's native scalar types."""

_NumPyScalar = _onp.integer | _onp.floating
"""NumPy's scalar types (e.g., np.int64, np.float64)."""

_SequenceOfScalars = Sequence[int | float]
"""A sequence (list, tuple) of numeric scalars."""

# =============================================================================
# CONCRETE TYPES - For external tools, I/O, plotting (NumPy only)
# These are the base types; hybrid types extend these with other arrays.
# =============================================================================

ConcreteScalar = _PythonScalar | _NumPyScalar
"""A concrete scalar value: Python int/float or numpy scalar. NumPy only.

Use for:

- External tool inputs (XFoil, AVL, MSES)
- File I/O
- Matplotlib plotting
- Anywhere concrete numeric values are required
"""

ConcreteVector = _onp.ndarray
"""A concrete 1D NumPy array. NumPy only.

Semantically indicates 1D data in concrete-only contexts.
"""

ConcreteArray = _onp.ndarray
"""A concrete NumPy array. NumPy only.

Use for:

- External tool inputs/outputs
- Interpolation lookup tables (points, values in interpn)
- File I/O
- Matplotlib plotting
"""

ConcreteVectorizable = ConcreteScalar | ConcreteArray
"""A concrete value that broadcasts element-wise: scalar OR array, NumPy only.

The NumPy-only equivalent of Vectorizable. Use for external tool parameters
that accept either scalars or arrays but cannot accept other arrays.

Examples:

- MSES: alpha, Re, mach parameters
- Any external tool that broadcasts over multiple operating points
"""

ConcreteArrayLike = (
    ConcreteScalar | Sequence["ConcreteScalar | ConcreteArrayLike"] | ConcreteArray
)
"""Permissive input for concrete array parameters. NumPy only.

Accepts scalars, sequences (including nested sequences), or ndarrays.
Use for function INPUTS to external tools that accept array-like values
but not other arrays.
"""

ConcreteVectorLike = ConcreteArrayLike
"""Permissive input for concrete vector parameters. NumPy only.

Semantically indicates 1D data; structurally identical to ConcreteArrayLike.
"""

ConcretePointLike = _SequenceOfScalars | ConcreteArray
"""A concrete 3D point [x, y, z] as sequence or ndarray. NumPy only.

Use for spatial point inputs in external tools or file I/O.
"""

# =============================================================================
# HYBRID TYPES - For bridge-layer functions (any library)
# These extend their Concrete counterparts by adding other arrays.
# =============================================================================

Scalar = ConcreteScalar | Unsolved
"""A scalar numeric value: Python int/float, numpy scalar, or an array without dimensions.

Use when a single numeric value is expected, but may be unknown in optimization.
"""

Vector = ConcreteVector | Unsolved
"""A 1D numeric array (vector): an array with one dimension.

Semantically indicates 1D data. Note that arrays with any number of dimensions
are the underlying type; this alias communicates dimensional intent.
"""

Array = ConcreteArray | Unsolved
"""An N-dimensional numeric array: an array of any library.

Use when an array of any dimensionality is expected.
"""

Vectorizable = ConcreteVectorizable | Unsolved
"""A value that broadcasts element-wise: scalar OR array, of any library.

Use for parameters that accept EITHER scalar OR array, where the function
will broadcast/vectorize element-wise. Examples:

- OperatingPoint: velocity, alpha, beta, p, q, r
- Atmosphere: altitude
- MassProperties: mass, x_cg, y_cg, z_cg, Ixx, etc.
- Dynamics state variables: x_e, z_e, speed, gamma, etc.

These parameters accept scalars for single-point calculations,
or arrays of the same shape for vectorized/broadcast calculations.
"""

ArrayLike = ConcreteArrayLike | Unsolved
"""Permissive input for array parameters: anything castable to an array.

Accepts scalars, sequences, ndarrays, or arrays of any library. Use for function
INPUTS where the value will be converted to an array internally via
``asarray()`` or similar.
"""

VectorLike = ArrayLike
"""Permissive input for vector parameters: anything castable to a 1D array.

Semantically indicates 1D data; structurally identical to ArrayLike.
"""

PointLike = ConcretePointLike | Unsolved
"""A 3D point [x, y, z] as sequence, ndarray, or array of any library.

Use for spatial point inputs in geometry functions.
"""
