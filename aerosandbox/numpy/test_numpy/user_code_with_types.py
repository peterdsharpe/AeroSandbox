"""
A user's code with the type aliases of `aerosandbox.numpy` in its annotations. The job "Types" of CI checks it with ty
and with pyright, so that both take these names, also as `asb.numpy.Scalar`. (Not a test of pytest: nothing to run.)
"""

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Scalar


def lift(density: np.Scalar, velocity: np.Vectorizable, area: np.Array, CL: Scalar) -> np.Array:
    return 0.5 * density * velocity**2 * area * CL


def mean(x: np.ArrayLike, point: np.PointLike, v: np.Vector, w: np.VectorLike) -> asb.numpy.Scalar:
    return np.mean(np.asarray(x)) + np.sum(np.asarray(point)) * 0


def scaled(x: np.ConcreteArray, factor: np.ConcreteScalar) -> np.ConcreteArray:
    return x * factor


print(lift(1.225, np.linspace(10, 20, 3), np.ones(3), 0.5), mean([1, 2], [0, 0, 0], np.zeros(3), [1.0]))
print(scaled(np.ones(2), 2), np.spacing(1.0), np.array([1.0]))
