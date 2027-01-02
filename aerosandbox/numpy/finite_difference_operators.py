"""Finite difference operators for the AeroSandbox NumPy-like interface.

This module computes finite-difference weights on one-dimensional grids with
arbitrary spacing, following Fornberg's method.
"""

from aerosandbox.numpy._dispatch import numpy as _onp
from aerosandbox.numpy.array import length
from aerosandbox.numpy.typing import ArrayLike, Array

__all__ = ["finite_difference_coefficients"]  # What `aerosandbox.numpy` takes from here

asarray, stack = _onp.asarray, _onp.stack


def finite_difference_coefficients(
    x: ArrayLike,
    x0: ArrayLike = 0,
    derivative_degree: int = 1,
) -> Array:
    """Compute the weights (coefficients) in compact finite difference formulas.

    Computes these weights for any order of derivative and to any order of accuracy
    on one-dimensional grids with arbitrary spacing. (Wording here is taken from the
    paper referenced below, as are the parameter descriptions.)

    Modified from an implementation of Fornberg's method [1]_.

    Complexity is O(derivative_degree * len(x) ^ 2).

    Parameters
    ----------
    x : ArrayLike
        The grid points (not necessarily uniform or in order) that you want to obtain
        weights for. You must provide at least as many grid points as the degree of
        the derivative that you're interested in, plus 1.

        The order of accuracy of your derivative depends in part on the number of grid
        points that you provide. Specifically:

            order_of_accuracy = n_grid_points - derivative_degree

        (This is in general; can be higher in special cases.)

        For example, if you're evaluating a second derivative and you provide three
        grid points, you'll have a first-order-accurate answer.

        (``x`` is denoted "alpha" in the paper.)
    x0 : ArrayLike, optional
        The location that you are interested in obtaining a derivative at. This need
        not be on a grid point. Default is 0. An array gives the coefficients for each of its
        elements, with the batch first: of shape `x0.shape + (len(x),)`.
    derivative_degree : int, optional
        The degree of the derivative that you are interested in obtaining. (Denoted
        "M" in the paper.) Default is 1.

    Returns
    -------
    Array
        A 1D array corresponding to the coefficients that should be placed on each
        grid point. In other words, the approximate derivative at ``x0`` is the dot
        product of ``coefficients`` and the function values at each of the grid
        points ``x``.

    Raises
    ------
    ValueError
        If ``derivative_degree`` is less than 1, or if fewer than
        (derivative_degree + 1) grid points are provided.

    References
    ----------
    .. [1] Fornberg, Bengt, "Generation of Finite Difference Formulas on Arbitrarily
           Spaced Grids". Oct. 1988. Mathematics of Computation, Volume 51,
           Number 184, pages 699-706.
           PDF: https://www.ams.org/journals/mcom/1988-51-184/S0025-5718-1988-0935077-0/S0025-5718-1988-0935077-0.pdf
           More detail: https://en.wikipedia.org/wiki/Finite_difference_coefficient
    """
    x = asarray(x)

    ### Check inputs
    if derivative_degree < 1:
        raise ValueError("The parameter derivative_degree must be an integer >= 1.")
    expected_order_of_accuracy = length(x) - derivative_degree
    if expected_order_of_accuracy < 1:
        raise ValueError(
            "You need to provide at least (derivative_degree+1) grid points in the x vector."
        )

    ### Implement algorithm; notation from paper in docstring.
    N = length(x) - 1

    # Of any numbers, in lists (not an array of objects, which `torch.compile()` can't trace)
    delta = [[[0] * (N + 1) for _ in range(N + 1)] for _ in range(derivative_degree + 1)]

    delta[0][0][0] = 1
    c1 = 1
    for n in range(
        1, N + 1
    ):  # TODO make this algorithm more efficient; we only need to store a fraction of this data.
        c2 = 1
        for v in range(n):
            c3 = x[n] - x[v]
            c2 = c2 * c3
            # if n <= M: # Omitted because d is initialized to zero.
            #     d[n, n - 1, v] = 0
            for m in range(min(n, derivative_degree) + 1):
                delta[m][n][v] = (
                    (x[n] - x0) * delta[m][n - 1][v] - m * delta[m - 1][n - 1][v]
                ) / c3
        for m in range(min(n, derivative_degree) + 1):
            delta[m][n][n] = (
                c1
                / c2
                * (
                    m * delta[m - 1][n - 1][n - 1]
                    - (x[n - 1] - x0) * delta[m][n - 1][n - 1]
                )
            )
        c1 = c2

    coefficients = delta[derivative_degree][-1]
    if isinstance(x0, (int, float)) or _onp.ndim(x0) == 0:  # The same as before, at once
        return asarray([*coefficients])
    # One coefficient for each grid point, along the last axis: for an array of `x0`, a batch first
    zero = 0 * asarray(x0)  # Of a list, too, which `0 *` would empty
    return stack([c + zero for c in coefficients], axis=-1)
