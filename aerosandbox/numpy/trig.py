"""Trigonometric functions with degree-based variants.

This module provides degree-based trigonometric functions as a convenience
wrapper around NumPy's radian-based functions.
"""

import numpy as _onp
from numpy import pi as _pi
from aerosandbox.numpy.array import asarray
from aerosandbox.numpy.determine_type import _accepts_numpy_arguments, is_casadi_type
from aerosandbox.numpy.typing import Vectorizable, Array

_deg2rad = _pi / 180.0
_rad2deg = 180.0 / _pi


@_accepts_numpy_arguments(_onp.degrees)
def degrees(x: Vectorizable) -> Array:
    """Convert an angle from radians to degrees.

    Parameters
    ----------
    x : Vectorizable
        Angle in radians.

    Returns
    -------
    Array
        Angle in degrees.

    See Also
    --------
    numpy.degrees : https://numpy.org/doc/stable/reference/generated/numpy.degrees.html
    """
    return asarray(x) * _rad2deg


@_accepts_numpy_arguments(_onp.radians)
def radians(x: Vectorizable) -> Array:
    """Convert an angle from degrees to radians.

    Parameters
    ----------
    x : Vectorizable
        Angle in degrees.

    Returns
    -------
    Array
        Angle in radians.

    See Also
    --------
    numpy.radians : https://numpy.org/doc/stable/reference/generated/numpy.radians.html
    """
    return asarray(x) * _deg2rad


def rad2deg(x: Vectorizable, *args, **kwargs) -> Array:
    """Convert an angle from radians to degrees.

    Unlike `degrees()`, this keeps the type of a column of pandas or of a masked array.

    Parameters
    ----------
    x : Vectorizable
        Angle in radians.
    *args, **kwargs
        Further arguments for `numpy.rad2deg()`.

    Returns
    -------
    Array
        Angle in degrees.
    """
    return degrees(x) if is_casadi_type(x) else _onp.rad2deg(x, *args, **kwargs)


def deg2rad(x: Vectorizable, *args, **kwargs) -> Array:
    """Convert an angle from degrees to radians.

    Unlike `radians()`, this keeps the type of a column of pandas or of a masked array.

    Parameters
    ----------
    x : Vectorizable
        Angle in degrees.
    *args, **kwargs
        Further arguments for `numpy.deg2rad()`.

    Returns
    -------
    Array
        Angle in radians.
    """
    return radians(x) if is_casadi_type(x) else _onp.deg2rad(x, *args, **kwargs)


def sind(x: Vectorizable) -> Array:
    """Compute the sine of an angle given in degrees.

    Parameters
    ----------
    x : Vectorizable
        Angle in degrees.

    Returns
    -------
    Array
        Sine of the angle.
    """
    return _onp.sin(radians(x))


def cosd(x: Vectorizable) -> Array:
    """Compute the cosine of an angle given in degrees.

    Parameters
    ----------
    x : Vectorizable
        Angle in degrees.

    Returns
    -------
    Array
        Cosine of the angle.
    """
    return _onp.cos(radians(x))


def tand(x: Vectorizable) -> Array:
    """Compute the tangent of an angle given in degrees.

    Parameters
    ----------
    x : Vectorizable
        Angle in degrees.

    Returns
    -------
    Array
        Tangent of the angle.
    """
    return _onp.tan(radians(x))


def arcsind(x: Vectorizable) -> Array:
    """Compute the inverse sine, returning result in degrees.

    Parameters
    ----------
    x : Vectorizable
        Value between -1 and 1.

    Returns
    -------
    Array
        Angle in degrees, in the range [-90, 90].
    """
    return degrees(_onp.arcsin(x))


def arccosd(x: Vectorizable) -> Array:
    """Compute the inverse cosine, returning result in degrees.

    Parameters
    ----------
    x : Vectorizable
        Value between -1 and 1.

    Returns
    -------
    Array
        Angle in degrees, in the range [0, 180].
    """
    return degrees(_onp.arccos(x))


def arctan2d(y: Vectorizable, x: Vectorizable) -> Array:
    """Compute the four-quadrant inverse tangent, returning result in degrees.

    Parameters
    ----------
    y : Vectorizable
        y-coordinate.
    x : Vectorizable
        x-coordinate.

    Returns
    -------
    Array
        Angle in degrees, in the range [-180, 180].

    See Also
    --------
    numpy.arctan2 : https://numpy.org/doc/stable/reference/generated/numpy.arctan2.html
    """
    return degrees(_onp.arctan2(y, x))
