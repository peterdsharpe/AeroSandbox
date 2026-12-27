"""
The fit of `FuselageXSec.xsec_perimeter()`: perimeter / (width + height) as a function of
h = ((width - height) / (width + height))^2, which is smooth where the width and the height are equal, and u = 1 / shape.

    F(h, u) = 2 - c(u) * (1 - h) * (1 + h p(u)) / (1 + h q(u))

c(u) = 2 - F(0, u) is a rational function, normalized so that the diamond (u = 1) has 2 - sqrt(2); p and q are cubic
polynomials. The exact perimeters come from quadrature, split where the curve is steepest, so that both integrands are
bounded.
"""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares


def quadrant_length(k, s):
    """The arc length of the superellipse |x|^s + |y / k|^s = 1 from (1, 0) to (0, k), for k <= 1."""
    if s == 1:
        return np.hypot(1, k)
    m = 0.5 ** (1 / s)
    near_x_axis = lambda t: (
        k * np.sqrt(1 + (t ** (s - 1) * (1 - t**s) ** (1 / s - 1)) ** 2 / k**2)
    )  # t = y / k
    near_y_axis = lambda x: np.sqrt(
        1 + (k * x ** (s - 1) * (1 - x**s) ** (1 / s - 1)) ** 2
    )
    options = {"limit": 500, "epsabs": 1e-14, "epsrel": 1e-13}
    return quad(near_x_axis, 0, m, **options)[0] + quad(near_y_axis, 0, m, **options)[0]


def exact(h, u):
    if u == 0:
        return 2.0
    k = (1 - h**0.5) / (1 + h**0.5)  # The smaller of width and height, over the larger
    return 2 * quadrant_length(k, 1 / u) / (1 + k)


us = np.linspace(0, 1, 101)
hs = np.concatenate([np.linspace(0, 0.98, 50), 1 - np.geomspace(0.02, 1e-4, 12)])
U, H = np.meshgrid(us, hs, indexing="ij")
F = np.vectorize(exact)(H, U)

r = 2 - 2**0.5


def corners(c, u):
    return (
        r
        * u
        * (1 + u * (c[0] + u * c[1]))
        / (1 + u * (c[2] + u * c[3]))
        * ((1 + c[2] + c[3]) / (1 + c[0] + c[1]))
    )


c = least_squares(lambda c: (2 - corners(c, us)) / F[:, 0] - 1, np.zeros(4)).x


def model(pq, U, H):
    p = pq[0] + U * (pq[1] + U * (pq[2] + U * pq[3]))
    q = pq[4] + U * (pq[5] + U * (pq[6] + U * pq[7]))
    return 2 - corners(c, U) * (1 - H) * (1 + H * p) / (1 + H * q)


pq = least_squares(lambda pq: (model(pq, U, H) / F - 1).ravel(), np.zeros(8)).x
error = model(pq, U, H) / F - 1
print("c(u) = u * (m0 + u * (m1 + u * m2)) / (1 + u * (d0 + u * d1)) with")
print(
    "  m:",
    r * np.array([1, c[0], c[1]]) * (1 + c[2] + c[3]) / (1 + c[0] + c[1]),
    "d:",
    c[2:],
)
print("p:", pq[:4], "q:", pq[4:])
print(
    f"Largest error: {np.abs(error).max():.2e}; for ellipses (shape 2): {np.abs(error[50]).max():.2e}"
)
