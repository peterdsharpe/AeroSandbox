"""NumPy's linear algebra, and the inverse of a small matrix whose entries are arrays."""

from typing import TYPE_CHECKING as _TYPE_CHECKING

from aerosandbox.numpy._dispatch import numpy as _onp

if _TYPE_CHECKING:  # What `globals().update()` below puts here, for type checkers
    from aerosandbox.numpy._linalg import *
from aerosandbox.numpy.array import inner, outer  # noqa: F401
from aerosandbox.numpy.typing import Scalar

globals().update(
    {k: getattr(_onp.linalg, k) for k in _onp.linalg.__all__ if k != "outer"}
)


def inv_symmetric_3x3(
    m11: Scalar,
    m22: Scalar,
    m33: Scalar,
    m12: Scalar,
    m23: Scalar,
    m13: Scalar,
) -> tuple[Scalar, Scalar, Scalar, Scalar, Scalar, Scalar]:
    """Explicitly compute the inverse of a symmetric 3x3 matrix.

    Input matrix (note symmetry):

        [m11, m12, m13]
        [m12, m22, m23]
        [m13, m23, m33]

    Output matrix (note symmetry):

        [a11, a12, a13]
        [a12, a22, a23]
        [a13, a23, a33]

    Parameters
    ----------
    m11, m22, m33 : Scalar
        Diagonal elements of the symmetric matrix.
    m12, m23, m13 : Scalar
        Off-diagonal elements (m12=m21, m23=m32, m13=m31).

    Returns
    -------
    tuple[Scalar, Scalar, Scalar, Scalar, Scalar, Scalar]
        The 6 unique elements of the inverse matrix, in the same order as
        the inputs.

    References
    ----------
    .. [1] https://math.stackexchange.com/questions/233378/
    """
    det = (
        m11 * (m33 * m22 - m23**2)
        - m12 * (m33 * m12 - m23 * m13)
        + m13 * (m23 * m12 - m22 * m13)
    )
    inv_det = 1 / det
    a11 = m33 * m22 - m23**2
    a12 = m13 * m23 - m33 * m12
    a13 = m12 * m23 - m13 * m22

    a22 = m33 * m11 - m13**2
    a23 = m12 * m13 - m11 * m23

    a33 = m11 * m22 - m12**2

    a11 = a11 * inv_det
    a12 = a12 * inv_det
    a13 = a13 * inv_det
    a22 = a22 * inv_det
    a23 = a23 * inv_det
    a33 = a33 * inv_det

    return a11, a22, a33, a12, a23, a13
