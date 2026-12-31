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

Hybrid Types Are `Any` to Type Checkers
---------------------------------------
The library of a hybrid value is whatever the user passed in: a float, a NumPy array,
a tensor of PyTorch, an array of JAX, or an unknown of an `Opti`. No static type can
say "the same kind as the input" for an attribute or a returned value, and a union of
these kinds can be neither indexed (a float has no ``[0]``) nor completed, so each
hybrid alias is `typing.Any` to type checkers: they check the names of arguments,
keywords and `Literal`s, not the library of a number. Their names say what is meant,
and the documentation shows them in signatures. They are for annotations only: at run
time, they leave out PyTorch and JAX, which AeroSandbox does not import, so
`isinstance(x, Scalar)` is False for a tensor. To ask what a value is, use
`np.is_number()` or `np.library_of()`. The `Concrete` aliases stay precise.

`Unsolved`, the type of the unknowns of an `Opti`, is here for annotations. Neither this
module nor the stub of `aerosandbox.numpy` imports PyTorch or JAX.
"""

from typing import TYPE_CHECKING, Any, Protocol, Sequence, TypeAlias
import numpy as _onp

# Public here, for annotations
from aerosandbox.numpy._unsolved import Unsolved as Unsolved

# =============================================================================
# BUILDING BLOCKS (internal use)
# =============================================================================

_PythonScalar = int | float
"""Python's native scalar types."""

# Not `integer | floating`: with that, ty 1.5.0 rejects `/` between two NumPy integers
# (`np.int64(1) / np.int64(2)`), and so every `Vectorizable / Vectorizable`. Go back to
# `integer | floating` once https://github.com/astral-sh/ty/issues/5402 is fixed.
_NumPyScalar = _onp.number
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


class _AnyArray(Protocol):
    """An array of any library: NumPy, PyTorch, JAX, or the unknowns of an `Opti`.

    What they all have. Only for the signatures of the stub of `aerosandbox.numpy`,
    where a function gives back the type of array that it gets. Floats and lists do
    not fit it.
    """

    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def ndim(self) -> int: ...
    def __array__(self) -> _onp.ndarray: ...
    def __getitem__(self, key: Any, /) -> Any: ...
    def __len__(self) -> int: ...
    def __neg__(self) -> Any: ...
    def __pos__(self) -> Any: ...
    def __abs__(self) -> Any: ...
    def __add__(self, other: Any, /) -> Any: ...
    def __radd__(self, other: Any, /) -> Any: ...
    def __sub__(self, other: Any, /) -> Any: ...
    def __rsub__(self, other: Any, /) -> Any: ...
    def __mul__(self, other: Any, /) -> Any: ...
    def __rmul__(self, other: Any, /) -> Any: ...
    def __truediv__(self, other: Any, /) -> Any: ...
    def __rtruediv__(self, other: Any, /) -> Any: ...
    def __pow__(self, other: Any, /) -> Any: ...
    def __rpow__(self, other: Any, /) -> Any: ...
    def __matmul__(self, other: Any, /) -> Any: ...
    def __rmatmul__(self, other: Any, /) -> Any: ...
    def __lt__(self, other: Any, /) -> Any: ...
    def __le__(self, other: Any, /) -> Any: ...
    def __gt__(self, other: Any, /) -> Any: ...
    def __ge__(self, other: Any, /) -> Any: ...


# =============================================================================
# HYBRID TYPES - For bridge-layer functions (any library)
# These extend their Concrete counterparts by adding other arrays. To type checkers,
# they are `Any` (at the end of this file): see "Hybrid Types Are `Any` to Type Checkers" above.
# =============================================================================

Scalar = ConcreteScalar | Unsolved
"""A scalar numeric value: Python int/float, numpy scalar, or an array without dimensions.

Use when a single numeric value is expected, but may be unknown in optimization.

To type checkers, this is `Any`: its library is whatever the user passed in (a float,
a NumPy array, a tensor, a JAX array, or a variable of `Opti`).
"""

Vector = ConcreteVector | Unsolved
"""A 1D numeric array (vector): an array with one dimension.

Semantically indicates 1D data. Note that arrays with any number of dimensions
are the underlying type; this alias communicates dimensional intent.

To type checkers, this is `Any`: its library is whatever the user passed in (a float,
a NumPy array, a tensor, a JAX array, or a variable of `Opti`).
"""

Array = ConcreteArray | Unsolved
"""An N-dimensional numeric array: an array of any library.

Use when an array of any dimensionality is expected.

To type checkers, this is `Any`: its library is whatever the user passed in (a float,
a NumPy array, a tensor, a JAX array, or a variable of `Opti`).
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

To type checkers, this is `Any`: its library is whatever the user passed in (a float,
a NumPy array, a tensor, a JAX array, or a variable of `Opti`).
"""

ArrayLike = ConcreteArrayLike | Unsolved
"""Permissive input for array parameters: anything castable to an array.

Accepts scalars, sequences, ndarrays, or arrays of any library. Use for function
INPUTS where the value will be converted to an array internally via
``asarray()`` or similar.

To type checkers, this is `Any`: its library is whatever the user passed in (a float,
a NumPy array, a tensor, a JAX array, or a variable of `Opti`).
"""

VectorLike = ArrayLike
"""Permissive input for vector parameters: anything castable to a 1D array.

Semantically indicates 1D data; structurally identical to ArrayLike.
"""

PointLike = ConcretePointLike | Unsolved
"""A 3D point [x, y, z] as sequence, ndarray, or array of any library.

Use for spatial point inputs in geometry functions.

To type checkers, this is `Any`: its library is whatever the user passed in (a float,
a NumPy array, a tensor, a JAX array, or a variable of `Opti`).
"""

# Only for type checkers: see "Hybrid Types Are `Any` to Type Checkers" above. Declared as aliases, so that pyright
# takes them in annotations, too
if TYPE_CHECKING:
    Scalar: TypeAlias = Any
    Vector: TypeAlias = Any
    Array: TypeAlias = Any
    Vectorizable: TypeAlias = Any
    ArrayLike: TypeAlias = Any
    VectorLike: TypeAlias = Any
    PointLike: TypeAlias = Any
