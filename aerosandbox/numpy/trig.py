"""Trigonometric functions with degree-based variants.

This module provides degree-based trigonometric functions as a convenience
wrapper around NumPy's radian-based functions.
"""

from aerosandbox.numpy._dispatch import numpy as _onp
from aerosandbox.numpy.typing import Vectorizable, Array

__all__ = ["sind", "cosd", "tand", "arcsind", "arccosd", "arctan2d"]  # What `aerosandbox.numpy` takes from here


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
    return _onp.sin(_onp.radians(x))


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
    return _onp.cos(_onp.radians(x))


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
    return _onp.tan(_onp.radians(x))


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
    return _onp.degrees(_onp.arcsin(x))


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
    return _onp.degrees(_onp.arccos(x))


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
    return _onp.degrees(_onp.arctan2(y, x))
