"""Functions for points that are closer together near the ends of an interval."""

from aerosandbox.numpy._dispatch import numpy as _onp
from aerosandbox.numpy.typing import Vectorizable, Array

__all__ = ["cosspace", "sinspace"]  # What `aerosandbox.numpy` takes from here


def _between(start: Vectorizable, stop: Vectorizable, fractions: _onp.ndarray) -> Array:
    """Return points between ``start`` and ``stop``, where the fractions are 0 and 1.

    As in `numpy.linspace()`, scalar ends give a vector, and vector ends give a matrix with
    one row for each fraction.
    """
    start, stop = _onp.asarray(start), _onp.asarray(stop)
    n_dimensions = max(_onp.ndim(start), _onp.ndim(stop))
    if n_dimensions:  # An axis for each of the ends
        fractions = _onp.reshape(fractions, (-1, *[1] * n_dimensions))
    return start * (1 - fractions) + stop * fractions


def cosspace(
    start: Vectorizable = 0.0,
    stop: Vectorizable = 1.0,
    num: int = 50,
) -> Array:
    """Return cosine-spaced numbers over a specified interval.

    Cosine spacing bunches points near both endpoints and is useful for
    polynomial interpolation because these correspond to Chebyshev nodes.

    Parameters
    ----------
    start : Vectorizable, optional
        The starting value of the sequence. Default is 0.0.
    stop : Vectorizable, optional
        The end value of the sequence. Default is 1.0.
    num : int, optional
        Number of samples to generate. Default is 50.

    Returns
    -------
    Array
        ``num`` cosine-spaced samples in the closed interval [start, stop].

    References
    ----------
    .. [1] Chebyshev nodes: https://en.wikipedia.org/wiki/Chebyshev_nodes
    .. [2] Explanation video: https://youtu.be/VSvsVgGbN7I
    """
    fractions = 0.5 + 0.5 * _onp.cos(_onp.linspace(_onp.pi, 0, num))
    return _between(start, stop, fractions)


def sinspace(
    start: Vectorizable = 0.0,
    stop: Vectorizable = 1.0,
    num: int = 50,
    reverse_spacing: bool = False,
) -> Array:
    """Return sine-spaced numbers over a specified interval.

    Sine spacing bunches points near the start of the interval by default.
    This is equivalent to half of a cosine-spaced distribution.

    Parameters
    ----------
    start : Vectorizable, optional
        The starting value of the sequence. Default is 0.0.
    stop : Vectorizable, optional
        The end value of the sequence. Default is 1.0.
    num : int, optional
        Number of samples to generate. Default is 50.
    reverse_spacing : bool, optional
        If True, bunch points near ``stop`` instead of ``start``.
        Default is False.

    Returns
    -------
    Array
        ``num`` sine-spaced samples in the closed interval [start, stop].

    References
    ----------
    .. [1] Explanation video: https://youtu.be/VSvsVgGbN7I
    """
    # 1 - cos(t), or its mirror image, sin(t), for t from 0 to pi / 2: with ends of exactly 0 and 1, and the start for one point
    if reverse_spacing:
        fractions = _onp.sin(_onp.linspace(0, _onp.pi / 2, num))
    else:
        fractions = 1 - _onp.sin(_onp.linspace(_onp.pi / 2, 0, num))
    return _between(start, stop, fractions)
