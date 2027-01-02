"""The linear dynamics of an airplane about a trim, from `Trim.linearize()`."""

import functools
from typing import TYPE_CHECKING, Any

import numpy as _onp

import aerosandbox.numpy as np
from aerosandbox.common import AeroSandboxObject
from aerosandbox.dynamics.flight_dynamics.airplane import _characteristic_polynomial, _modes
from aerosandbox.numpy._dispatch import _precision
from aerosandbox.numpy.typing import Array, Vectorizable

if TYPE_CHECKING:
    from aerosandbox.dynamics.flight_dynamics.trim import Trim

_LONGITUDINAL, _LATERAL = (0, 2, 4, 7), (1, 3, 5, 6)  # Of the states u, v, w, p, q, r, phi, theta


class LinearizedFlight(AeroSandboxObject):
    """
    The linear dynamics of an airplane about a trim: d(x)/dt = A @ x + B @ u, for small changes x of its state and u of
    its inputs from those of the trim. `Trim.linearize()` makes it; `asb.LinearizedFlight(trim, A, B)` takes matrices of
    your own, such as with a thrust that changes with the speed (see `Trim.linearize()`).
    Experimental: its names, arguments and results may change in any 5.x release.

    Attributes
    ----------
    A : Array
        The derivatives of the rates of the states by the states, of shape (..., 8, 8), with the axes of the trim's batch
        first. The thrust stays the same when the speed changes: a propeller's falls as the speed grows, which damps
        the phugoid; `Trim.linearize()` shows how to put that in.
    B : Array
        The derivatives of the rates of the states by the inputs, of shape (..., 8, len(inputs)).
    states : tuple[str, ...]
        The states, those of `asb.DynamicsRigidBody3DBodyEuler`: "u", "v", "w", the velocity in body axes (x forward,
        y right, z down) [m/s]; "p", "q", "r", the angular velocity in body axes [rad/s]; "phi" and "theta", the bank
        and pitch angles [rad]. The heading and the position don't change the others.
    inputs : tuple[str, ...]
        The trim's `controls`, whose deflections are in degrees, and "thrust" [N], which acts along the trim's thrust
        line.
    trim : Trim
        The trim.
    """

    states = ("u", "v", "w", "p", "q", "r", "phi", "theta")

    def __init__(self, trim: "Trim", A: Array, B: Array):
        self.trim = trim
        self.A = A
        self.B = B

    @property
    def inputs(self) -> tuple[str, ...]:
        return (*self.trim.controls, "thrust")

    def __repr__(self) -> str:
        return f"LinearizedFlight(states={self.states}, inputs={self.inputs}, shape of A {np.shape(self.A)})"

    def modes(self) -> dict[str, dict[str, Vectorizable]]:
        """
        Compute the dynamic modes: those of `asb.get_modes()`, with the same names and keys, from these dynamics.

        So they hold in climbs and descents, turns, and with a thrust line off the center of gravity, where
        `get_modes()`, whose equations are those of straight and level flight, can be wrong: in a climb, it can give
        the spiral's sign wrong. They also count the added mass of the air, which `get_modes()` leaves out: with it, the
        roll mode of a light airplane is 11% slower, and its short period oscillates 13% more slowly. They leave out that
        the air's density changes with the height, which makes the phugoid of a transport at 11 km faster and less damped
        than they say (see `Trim.linearize()`).

        In straight flight without sideslip, the longitudinal states (u, w, q, theta) and the lateral ones (v, p, r,
        phi) do not act on each other, so each has a characteristic polynomial of its own, whose roots are named by
        the rules of `get_modes()`. Where they are coupled, as in a turn or with one engine out, the longitudinal
        modes are the four eigenvalues that the coupling carries on from those of the longitudinal states alone, and
        the lateral modes are the other four: the factors of the characteristic polynomial of all eight that continue
        those of the two groups, by Newton's method from them. Where a longitudinal and a lateral eigenvalue come close,
        so that the factors can't be told apart, all modes are NaN. In an optimization, the names are decided and
        held as in `get_modes()`, whose notes tell how, with the same warnings.

        Returns
        -------
        dict[str, dict[str, Vectorizable]]
            As `get_modes()`: "phugoid", "short_period", "roll_subsidence", "dutch_roll" and "spiral", each with the
            keys that it gives, and the shape of the trim's batch.
        """
        trim = self.trim
        return _modes_of(self.A, trim.g, trim.op_point.velocity, trim.aero["CD"], trim.aero["CL"])

    def characteristic_polynomial(self) -> Array:
        """
        Give the characteristic polynomial det(s * I - A) of all eight states, whose roots are the eigenvalues of the
        modes: for constraints on the modes in an optimization that hold where modes merge, and in turns, too.

        Its coefficients are sums of products of the entries of `A`, so they are smooth (C-infinity) functions of the
        design everywhere, and finite, as those of `get_characteristic_polynomials()`, whose notes show how to
        constrain the modes with them. Here the polynomial is of the eighth degree, and has the roots of both of those.

        Returns
        -------
        Array
            The coefficients [1, a7, a6, ..., a0] of s^8 + a7 * s^7 + ... + a0, highest power first as from `np.poly()`,
            so that `np.polyval(p, s)` gives its value and `np.roots(p)` the eigenvalues [1/sec]. Of shape (9, ...),
            with the trim's batch after the coefficients, as in `get_characteristic_polynomials()`.

        Notes
        -----
        **No real eigenvalue faster than sigma.** p(sigma) is the product of (sigma - eigenvalue) over the eight
        eigenvalues. So p(sigma) < 0 exactly where an odd number of real eigenvalues are above sigma. The phugoid and
        the short period are usually complex pairs, which don't change the sign. While at most one real eigenvalue can
        be above sigma, such as the spiral's, p(sigma) >= 0 says that none is. For a spiral that doubles in no less
        than 20 s, in a climb:

        >>> trim = asb.Trim(airplane, asb.OperatingPoint(velocity=15), mass_props, ["Elevator"], flight_path_angle_deg=6)
        >>> p = trim.linearize().characteristic_polynomial()
        >>> spiral_is_slow = np.polyval(p, np.log(2) / 20) >= 0

        Its size is about the product of the sizes of the eigenvalues; divide it by a fixed number of that size to
        scale it. a0 = p(0) < 0 means a real positive eigenvalue.
        """
        return np.stack(np.broadcast_arrays(1.0, *_coefficients(self.A)))


def _modes_of(A, g: float, velocity: Vectorizable, CD: Vectorizable, CL: Vectorizable) -> dict[str, dict[str, Vectorizable]]:
    """
    The modes of `LinearizedFlight.modes()` from its `A` (..., 8, 8), with the approximations of the phugoid of
    `get_modes()` from the speed and the lift and drag coefficients; also for `asb.review()`.
    """
    longitudinal, lateral = _split_characteristic_polynomial(A)
    modes = _modes(longitudinal, lateral, roll_damping=A[..., 3, 3])
    shape = np.shape(A)[:-2]  # Of the batch
    modes["phugoid"]["eigenvalue_imag_approx"] = np.broadcast_to(2**0.5 * g / velocity, shape)
    modes["phugoid"]["damping_ratio_approx"] = np.broadcast_to(2**-0.5 * CD / CL, shape)
    return modes


def _coefficients(A) -> list:
    """
    The coefficients [a_{n-1}, ..., a_0] of det(s * I - A) for matrices A (..., n, n), by the recursion of Faddeev and
    LeVerrier: M_1 = I, a_{n-k} = -trace(A M_k) / k, M_{k+1} = A M_k + a_{n-k} I.
    """
    n = np.shape(A)[-1]
    identity = _onp.eye(n)
    coefficients = []
    M: Any = identity
    for k in range(1, n + 1):
        AM = A @ M
        coefficient = -sum(AM[..., i, i] for i in range(n)) / k
        coefficients.append(coefficient)
        M = AM + np.asarray(coefficient)[..., None, None] * identity
    return coefficients


def _matrix(rows: list[list]) -> Array:
    """A matrix (..., n, m) of nested lists of its entries, which may be numbers or arrays."""
    entries = np.broadcast_arrays(*[entry for row in rows for entry in row])
    return np.reshape(np.stack(entries, axis=-1), (*np.shape(entries[0]), len(rows), len(rows[0])))


def _split_characteristic_polynomial(A, steps: int = 8) -> tuple[tuple, tuple]:
    """
    Split the characteristic polynomial of A (..., 8, 8) into two of the fourth degree, of the longitudinal modes and
    of the lateral ones: those that continue the polynomials of the longitudinal and the lateral states alone, by Newton's
    method from them. Where these states do not act on each other, these are the factors, and the steps change nothing.
    Returns the coefficients (a3, a2, a1, a0) of each; NaN where the steps have not converged, to sqrt(eps) of the sizes
    of the products in each coefficient.
    """

    def block(states):
        return [[A[..., i, j] for j in states] for i in states]

    a = list(_characteristic_polynomial(block(_LONGITUDINAL)))
    b = list(_characteristic_polynomial(block(_LATERAL)))
    target = _coefficients(A)

    def residuals_and_sizes(a, b):
        pa, pb = [1.0, *a], [1.0, *b]
        terms = [[pa[i] * pb[k - i] for i in range(5) if 0 <= k - i <= 4] for k in range(1, 9)]
        return [sum(t) - c for t, c in zip(terms, target)], [
            sum(np.abs(x) for x in t) + np.abs(c) for t, c in zip(terms, target)
        ]

    for _ in range(steps):
        pa, pb = [1.0, *a], [1.0, *b]
        residuals, _ = residuals_and_sizes(a, b)
        zero = 0 * A[..., 0, 0]
        # The derivatives of the coefficient of s^(8 - k) of the product by a_i and by b_i
        jacobian = _matrix(
            [
                [pb[k - i] if 0 <= k - i <= 4 else zero for i in range(1, 5)]
                + [pa[k - i] if 0 <= k - i <= 4 else zero for i in range(1, 5)]
                for k in range(1, 9)
            ]
        )
        step = np.linalg.solve(jacobian, np.stack(np.broadcast_arrays(*residuals), axis=-1)[..., None])[..., 0]
        a = [a[i] - step[..., i] for i in range(4)]
        b = [b[i] - step[..., 4 + i] for i in range(4)]

    residuals, sizes = residuals_and_sizes(a, b)
    tolerance = _precision(A) ** 0.5
    has_converged = functools.reduce(np.logical_and, [np.abs(r) <= tolerance * s for r, s in zip(residuals, sizes)])
    longitudinal, lateral = [tuple(np.where(has_converged, x, np.nan) for x in coefficients) for coefficients in (a, b)]
    return longitudinal, lateral
