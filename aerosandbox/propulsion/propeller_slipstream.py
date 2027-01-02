"""
The velocity that a propeller adds to the air around it, for the lifting lines and the vortex lattice method.

Experimental: its names, arguments and results may change in any 5.x release.
"""

import functools
import threading

import numpy as onp

from aerosandbox.common import AeroSandboxObject
from aerosandbox.geometry._common import _as_points
from aerosandbox.numpy._dispatch import scan
from aerosandbox.numpy.typing import Array, ArrayLike, Vectorizable
from aerosandbox.performance import OperatingPoint
from aerosandbox.propulsion.propeller import Propeller
import aerosandbox.numpy as np


class PropellerSlipstream(AeroSandboxObject):
    """
    The velocity that a propeller adds to the air around it, from the results of `BladeElementMomentum`.

    It is a function of points, for the `added_velocity` of `VortexLatticeMethod`, `LiftingLine` and
    `NonlinearLiftingLine`, such as a wing behind the propeller.

    The model:

    * Each annulus that a station of the blade sweeps has the mean axial velocity and swirl of blade element momentum
      theory: far behind the disk, the added axial velocity is u = B T' / m' and the swirl is K / r, with K = B Q' / m',
      where B is the number of blades, T' and Q' are the thrust and the torque of a blade per unit length, and m' = 2 pi
      r rho Va is the mass flow per unit radius. These include Prandtl's tip and hub losses.

    * The radial profiles of u and K far downstream are sums of the first `n_terms` of the functions x (1 - x)^(3/2)
      J_n(x) of x = r^2 / R^2, with polynomials J_n that make them orthonormal in the kinetic energy of the far wake (the
      mean square of u, or of K / r, over the disk). Each profile is the projection, in that norm, of the annuli's values
      interpolated linearly in x, from zero at the hub to zero at the tip (where Prandtl's hub and tip losses vanish),
      with one condition: the thrust and the torque are exactly those of `BladeElementMomentum` (the fluxes of momentum
      and angular momentum through the annuli). As the functions of fewer terms are among those of more, the error in
      that norm can only fall with more terms, towards zero (about as 1 / n_terms, the slowest near the hub and the
      tip). So the profiles converge in that norm, and, as the interpolated values are continuous, also at each point;
      the loads on a wing, which sees the profiles point by point, converge with them, but not monotonically (see
      `n_terms`). Both profiles are about zero inside the
      hub, which carries no load, and exactly zero on the axis: the hub's vorticity is spread over the rise of Prandtl's
      hub loss, and no vortex lies on the axis. Each function, and so the field, is smooth (C^infinity) but at the
      slipstream's edge, where it has a continuous slope.

    * The axial and radial velocities grow from upstream to far downstream as in the linearized solution of an actuator
      disk with this load (by the method of Conway, "Analytical solutions for the actuator disk with variable radial
      distribution of load", J. Fluid Mech. 297, 1995, https://doi.org/10.1017/S0022112095003120), to the order of the
      profiles. For each function, the velocities agree with a direct Biot-Savart integration of the vortex rings of
      its wake to about 1e-11; ahead of the disk and beside the slipstream, the flow has no vorticity. At the disk, the
      added axial velocity is half that far downstream. An actuator disk sheds its vorticity at once, which gives the
      radial velocity a kink across the disk: here, the disk has the axial depth h of the blades (the mean of chord
      times sine of twist), as the distance |z| from it is h log(2 cosh(z / h)) throughout, which is |z| to exp(-2 |z| /
      h). So the velocities are smooth, and exact to that order beyond a few depths.

    * The slipstream contracts by the momentum theory of a uniform disk, with the mean axial velocity at the disk (Veldhuis,
      "Propeller wing aerodynamic interference", PhD thesis, TU Delft, 2005,
      https://resolver.tudelft.nl/uuid:8ffbde9c-b483-40de-90e0-97095202fbe3): its radius far downstream is R / sqrt(2) in
      hover. All stream tubes contract by the same ratio, which is right for a uniform load only, and the contracted field
      is divergence-free only to that order: its divergence is up to 3% of its velocity gradient in cruise, and 9% in
      hover.

    * The swirl is K / r along each stream tube, so the angular momentum stays. It starts at the disk over the same depth
      h, as (1 + z / (h log(2 cosh(z / h)))) / 2.

    * At an angle of attack of the propeller's axis, the slipstream is skewed as Coleman's cylindrical wake (Coleman,
      Feingold and Stempin, NACA ARR L5E10, 1945): its axis goes with the component of the freestream in the disk's plane,
      divided by the axial velocity at the disk. The added velocity stays along the propeller's axis.

    Assumptions and limits:

    * Linearized theory, so the shape of the growth with distance is that of a lightly loaded disk. The contraction
      corrects the radius, but not the shape.

    * No mixing at the edge of the slipstream (it does not spread with distance), no individual blades (no tip vortices,
      only their mean), and no effect of the wing on the slipstream (it does not bend around the wing). The slipstream does
      not curve with the airplane's rotation.

    * Against NACA TR 1263, the vortex lattice's lift slope is 6% too low at Tc'' = 0.50 and 0.71 and 11% too high at
      Tc'' = 0.91 (V / (V + dV) = 0.3): a prescribed jet in potential flow gives too much lift near static thrust. See
      the guide on vortex lattices and lifting lines.

    * Far away, rounding does not grow: ahead of the disk and on its axis, the field falls as 1 / distance^2, to 1e-8
      of the velocity at the disk at 1e4 radii.

    * As in `BladeElementMomentum`, only the freestream along the axis counts for the propeller's load: its normal force
      and 1P loads at an angle of attack are neglected.

    Experimental: its names, arguments and results may change in any 5.x release.

    Examples
    --------
    >>> import aerosandbox as asb
    >>> import aerosandbox.numpy as np
    >>> propeller = asb.Propeller.from_diameter_and_pitch(diameter=0.25, pitch=0.13, xyz_c=[0, 0.4, 0])
    >>> op_point = asb.OperatingPoint(velocity=10)
    >>> results = asb.BladeElementMomentum(propeller=propeller, op_point=op_point, rpm=6000).run()
    >>> slipstream = asb.PropellerSlipstream(propeller, op_point, results)
    >>> velocities = slipstream(np.array([[0.2, 0.4, 0.0], [0.2, 0.6, 0.0]]))  # [m/s], shape (2, 3)

    Several propellers add up, as in `added_velocity=lambda points: slipstream_1(points) + slipstream_2(points)`. For the
    propellers of an airplane, use `airplane.propulsors`, which has the mirror images of symmetric ones, which turn the
    other way.
    """

    # Counts and indices, which fix the layout of the model
    _decides_the_model = ("n_terms",)

    def __init__(
        self,
        propeller: Propeller,
        op_point: OperatingPoint,
        results: dict[str, Vectorizable],
        *,
        n_terms: int = 48,
    ):
        """
        Set up the slipstream of a propeller.

        Parameters
        ----------
        propeller : Propeller
            The propeller, in the geometry axes of the airplane: its center, thrust direction, and sense of rotation.
        op_point : OperatingPoint
            The operating point at which the propeller was analyzed, one of them: its airspeed, flow angles, and density.
        results : dict[str, Vectorizable]
            The results of `BladeElementMomentum(propeller, op_point, ...).run()`, for this one operating point.
        n_terms : int
            The number of terms of the radial profiles of axial velocity and swirl. The profiles converge as it grows;
            most slowly near the hub and the tip, where Prandtl's losses rise as the square root of the distance. The
            default is from a study of one propeller ahead of a wing (`studies/PropellerSlipstream`, with the vortex
            lattice): there, the lift that it adds and the rolling moment of its swirl are within 1% of their values
            with 120 terms, in cruise and near static thrust. With 10 terms, they can be 5% and 15% off; the lift slope of
            the wing of NACA TR 1263 behind its two propellers converges faster. The cost of the field grows about in
            proportion to the number of terms: about 0.2 microseconds per point and term, on one core. Under
            `jax.jit`, every step of the field's loops is compiled (the largest, Miller's recurrence, has 302 at 48
            terms), and compiling the value and the gradient takes about 3 s with 8 terms, 5 s with 12, 15 s with 24
            and 45 to 90 s with 48. Where that matters, use fewer terms, at a cost in convergence: with 24, the loads
            above are within about 3% of their converged values, with 12 up to 17%.
        """
        if len(np.shape(results["thrust_per_length"])) != 1:
            raise ValueError(
                "`results` must be those of one operating point, with one value per station. For several, make a "
                "slipstream for each."
            )
        if n_terms < 1:
            raise ValueError("`n_terms` must be at least 1.")
        self.propeller = propeller
        self.op_point = op_point
        self.results = results
        self.n_terms = n_terms

    def _terms(self) -> tuple:
        """
        Return what doesn't depend on the points: the coefficients of the axial and swirl profiles and of the field, the
        mean added velocity at the disk, the blades' depth, the axis downstream, the axial speed at the disk, and the skew.

        They are computed from the attributes at each call, so that derivatives by them, also through the object as a
        tree of JAX or PyTorch, and changes to them, reach the field. Where the attributes are all numbers, they are kept
        in `_TERMS` for the next calls with the same values, of this or another slipstream.
        """
        try:
            key = _key((self.propeller, self.op_point, self.results, self.n_terms), set())
        except _NotNumbers:
            return self._compute_terms()
        with _TERMS_LOCK:
            terms = _TERMS.pop(key, None)
        if terms is None:  # Computed outside the lock, so that threads don't wait on each other
            terms = tuple(_read_only(x) for x in self._compute_terms())
        with _TERMS_LOCK:
            _TERMS[key] = terms
            if len(_TERMS) > _TERMS_SIZE:
                _TERMS.pop(next(iter(_TERMS)), None)
        return terms

    def _compute_terms(self) -> tuple:
        """`_terms()`, computed."""
        propeller, op_point, n_terms = self.propeller, self.op_point, self.n_terms
        results = {k: np.adopt(v) for k, v in self.results.items()}
        r = results["r"]
        n_stations = np.length(r)

        ##### The annuli: the stations are in the middle of equal parts of each section
        n_sections = len(propeller.xsecs) - 1
        resolution = n_stations // n_sections
        stations = np.arange(n_stations)
        section = stations // resolution
        fraction = (stations % resolution + 1) / resolution
        interpolate = np.zeros((n_stations, n_sections + 1))
        interpolate[stations, section] = 1 - fraction
        interpolate[stations, section + 1] = fraction
        difference = np.zeros((n_stations, n_sections + 1))
        difference[stations, section] = -1
        difference[stations, section + 1] = 1
        radii = np.array([xsec.radius for xsec in propeller.xsecs])
        outer_edges = interpolate @ radii
        widths = (difference @ radii) / resolution
        if not np.is_symbolic([r, radii]) and not np.allclose(outer_edges - widths / 2, r, rtol=1e-9, atol=0):
            raise ValueError(
                "`results` do not fit the stations of this propeller: they must be those of "
                "`BladeElementMomentum(propeller, ...)` for this same propeller."
            )
        tip_radius = propeller.xsecs[-1].radius
        hub_radius = propeller.xsecs[0].radius

        ##### The far wake of each annulus, from the momentum balance of blade element momentum theory
        mass_flow_per_radius = (
            2
            * np.pi
            * r
            * op_point.atmosphere.density()
            * results["velocity"]
            * np.sind(results["phi_deg"])
        )
        n_blades = propeller.n_blades
        disk_velocity = n_blades * results["thrust_per_length"] / mass_flow_per_radius / 2
        angular_momentum = n_blades * results["torque_per_length"] / mass_flow_per_radius

        ##### The radial profiles far downstream: of the axial velocity u and of K, sums of n_terms functions x (1 - x)^(3/2)
        # J_n(x) of x = r^2 / R^2, with polynomials J_n orthonormal in the kinetic energy of the far wake, of u^2 or of
        # (K / r)^2 over the area (see `_recurrence`). Each profile is the projection, in that norm, of the annuli's values
        # interpolated linearly in x, from zero at the hub to zero at the tip (where Prandtl's hub and tip losses vanish),
        # but with the flux of momentum or of angular momentum (the thrust or the torque) exactly that of the annuli, as
        # `BladeElementMomentum` sums them.
        at_stations = (r / tip_radius) ** 2
        weights = mass_flow_per_radius * widths
        # Over each part of x between the hub, the stations and the tip, in t = sqrt(1 - x), in which the integrands are
        # polynomials of a degree that Gauss's rule of n_terms + 4 points integrates exactly
        hub = np.reshape(hub_radius / tip_radius, (1,)) ** 2
        ends = np.concatenate([(1 - np.concatenate([hub, at_stations])) ** 0.5, np.zeros(1)])
        # The nodes a row: a vector would go with a column of as many parts as an ambiguous pair, which arrays of an
        # optimization refuse
        nodes, node_weights = (onp.reshape(v, (1, -1)) for v in onp.polynomial.legendre.leggauss(n_terms + 4))
        outer, inner = np.reshape(ends[:-1], (-1, 1)), np.reshape(ends[1:], (-1, 1))
        t = (outer + inner) / 2 + (outer - inner) / 2 * nodes
        x = 1 - t**2
        along = (x - 1 + outer**2) / (outer**2 - inner**2)  # The fraction of the way along each part

        def fit(values, power):
            recurrence = _recurrence(n_terms, power)
            J = np.stack(_orthonormal(x, recurrence))  # Of shape (n_terms, parts, nodes)
            weighted = (outer - inner) * node_weights * t**4 * x ** (power - 1)  # dx = 2 t dt
            # Of the values at the parts' outer and inner ends; the hub's and the tip's are zero
            by_outer, by_inner = (np.sum(J * (weighted * share), axis=-1) for share in (1 - along, along))
            projection = (by_outer[:, 1:] + by_inner[:, :-1]) @ values
            flux = (np.stack(_orthonormal(at_stations, recurrence)) * (at_stations * (1 - at_stations) ** 1.5)) @ weights
            excess = flux @ projection - np.sum(weights * values)
            return projection - flux * excess / (flux @ flux)

        axial_terms, swirl_terms = fit(disk_velocity, 2), fit(angular_momentum, 1)
        integrals, field = _field_of_profiles(n_terms)
        mean_disk_velocity = integrals @ axial_terms
        field_terms = field.T @ axial_terms
        depth = np.sum(results["chord"] * np.sind(results["twist_deg"]) * widths) / np.sum(widths)

        ##### The propeller's axes, and the freestream
        axis = -propeller.xyz_normal / np.linalg.norm(propeller.xyz_normal)  # Downstream
        u, v, w = op_point.convert_axes(-1, 0, 0, from_axes="wind", to_axes="geometry")
        freestream = op_point.velocity * np.stack([u, v, w])  # Of the air, relative to the airplane
        axial_freestream = np.sum(freestream * axis)
        disk_speed = axial_freestream + mean_disk_velocity
        skew = (freestream - axial_freestream * axis) / disk_speed  # Coleman's tan(chi), as a vector in the disk
        return axial_terms, swirl_terms, field_terms, mean_disk_velocity, depth, axis, disk_speed, skew

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(propeller={self.propeller})"

    def __call__(self, points: ArrayLike) -> Array:
        """
        Return the velocity that the propeller adds to the air at some points, without the freestream.

        Parameters
        ----------
        points : ArrayLike
            The points, in geometry axes [m], as an array of shape (..., 3).

        Returns
        -------
        Array
            The added velocities, in geometry axes [m/s], as an array of shape (..., 3).
        """
        axial_terms, swirl_terms, field_terms, mean_disk_velocity, depth, axis, disk_speed, skew = self._terms()
        propeller = self.propeller
        tip_radius = propeller.xsecs[-1].radius

        ##### Each point, relative to the slipstream's axis
        vectors = _as_points(points) - np.array(propeller.xyz_c)
        # The xyz vectors as rows of the points' rank: a vector of 3 would multiply a column of 3 points as an ambiguous
        # pair, which arrays of an optimization refuse
        axis, skew = (np.reshape(v, (1,) * (np.ndim(vectors) - 1) + (3,)) for v in (axis, skew))
        z = np.sum(vectors * axis, axis=-1)[..., None]
        offsets = vectors - z * axis - z * skew  # From the skewed axis, in the disk's plane
        r2 = np.sum(offsets**2, axis=-1)[..., None]
        contraction2 = disk_speed / (
            disk_speed + mean_disk_velocity * z / (z**2 + tip_radius**2) ** 0.5
        )  # Of the radius of the stream tubes, squared
        rho2 = r2 / contraction2  # Radius at the disk of the stream tube through the point, squared

        # Smoothly over the blade's axial depth: s is |z| beyond a few depths, to exp(-2 |z| / depth)
        smooth_distance = np.softmax(z, -z, softness=depth)
        x = rho2 / tip_radius**2
        outside = np.maximum(1 - x, 0) ** 1.5  # Its value and slope are zero at the edge, from both sides
        # The polynomials, also beyond the edge, where they are multiplied by zero, from x = 1 on
        x_inside = np.where(x < 1, x, 1)
        load = x * outside * _series(axial_terms, _orthonormal(x_inside, _recurrence(self.n_terms, 2)))
        axial, radial = _field(rho2, z, smooth_distance, tip_radius, field_terms, load)
        onset = (1 + z / smooth_distance) / 2  # Of the swirl
        # The swirl is K / r along each stream tube, so K / r^2 = K / x / R^2 / contraction^2, smooth on the axis
        swirl = (
            outside
            * _series(swirl_terms, _orthonormal(x_inside, _recurrence(self.n_terms, 1)))
            / tip_radius**2
            * onset
            / contraction2
        )

        sense = 1 if propeller.rotation == "right" else -1
        normal = -axis
        return (
            axial * axis
            + radial * offsets / contraction2**0.5
            + sense * swirl * np.cross(normal, offsets)
        )


_TERMS: dict = {}  # Of `_terms()`, by `_key()` of what they depend on: the most recently used last
_TERMS_SIZE = 256
_TERMS_LOCK = threading.Lock()  # Threads share `_TERMS`: its evictions go under it


class _NotNumbers(Exception):
    """Something in the inputs of `_terms()` is not a plain number: an unknown, a tensor, or of an unknown kind."""


def _key(x, seen: set) -> tuple:
    """
    Return all that `x` is made of, exactly, as a key: of objects their class and attributes, of lists, tuples and
    dictionaries their items, of arrays of NumPy their type, shape and bytes. Raise `_NotNumbers` if something is not a
    plain number, string, or None, or `x` contains itself.
    """
    if isinstance(x, (AeroSandboxObject, list, tuple, dict)):
        if id(x) in seen:
            raise _NotNumbers
        seen = seen | {id(x)}
        if isinstance(x, AeroSandboxObject):
            return (type(x).__qualname__, _key(vars(x), seen))
        if isinstance(x, dict):
            if not all(isinstance(k, str) for k in x):
                raise _NotNumbers
            return (type(x).__name__,) + tuple((k, _key(v, seen)) for k, v in x.items())
        return (type(x).__name__,) + tuple(_key(v, seen) for v in x)
    if x is None or isinstance(x, (str, bool, int, onp.bool_)):
        return (type(x).__name__, x)
    if isinstance(x, (float, onp.number, onp.ndarray)) and onp.asarray(x).dtype.kind in "biuf":
        x = onp.asarray(x)  # By its bits: -0.0 is not 0.0
        return (type(x).__name__, x.dtype.str, x.shape, x.tobytes())
    raise _NotNumbers


def _read_only(x):
    """A copy of a number or an array of NumPy, read-only."""
    x = onp.array(x)
    x.flags.writeable = False
    return x


@functools.cache
def _recurrence(n_terms: int, power: int) -> tuple[onp.ndarray, onp.ndarray]:
    """
    Return the recurrence of the polynomials J_n, n < n_terms, orthonormal over 0 < x < 1 with the weight x^power (1 -
    x)^3 (Jacobi's P_n^(power, 3)(1 - 2 x), normalized): a_n and b_n of x J_n = b_(n+1)^(1/2) J_(n+1) + a_n J_n + b_n^(1/2)
    J_(n-1), with J_0 = b_0^(-1/2).

    So the profiles x (1 - x)^(3/2) J_n(x) of x = r^2 / R^2 are orthonormal with the weight x^(power - 2): with power 2, in
    the mean square over the disk's area, and with power 1, in that of the profile divided by r. They are C^1 at the edge,
    x = 1, and zero on the axis.
    """
    nodes, node_weights = onp.polynomial.legendre.leggauss(n_terms + 5)  # Exact for these polynomials
    x = (nodes + 1) / 2
    weight = node_weights / 2 * x**power * (1 - x) ** 3
    a, b = onp.zeros(n_terms), onp.zeros(n_terms)
    b[0] = onp.sum(weight)
    previous, current = onp.zeros_like(x), onp.ones_like(x) / b[0] ** 0.5
    for n in range(n_terms):  # Stieltjes's procedure
        a[n] = onp.sum(weight * x * current**2)
        following = (x - a[n]) * current - b[n] ** 0.5 * previous
        if n + 1 < n_terms:
            b[n + 1] = onp.sum(weight * following**2)
            previous, current = current, following / b[n + 1] ** 0.5
    return a, b


@functools.cache
def _field_of_profiles(n_terms: int) -> tuple[onp.ndarray, onp.ndarray]:
    """
    Return, for each axial profile x (1 - x)^(3/2) J_n(x) of `_recurrence(n_terms, 2)`, its integral over 0 < x < 1, of
    shape (n_terms,), and, as the load of an actuator disk of radius 1 (see `_field`), the coefficients A_k of its Psi =
    sum of A_k P_2k(mu) q_2k(lambda), of shape (n_terms, n_terms + 3).
    """
    recurrence = _recurrence(n_terms, 2)
    t, t_weights = onp.polynomial.legendre.leggauss(n_terms + 4)  # In t = (1 - x)^(1/2), exact
    t, t_weights = (t + 1) / 2, t_weights / 2
    profiles = 2 * t**4 * (1 - t**2) * onp.stack(_orthonormal(1 - t**2, recurrence))
    integrals = profiles @ t_weights

    # On the disk, mu = (1 - x)^(1/2) and dPsi/dz = sum of A_k P_2k(mu) q_2k'(0) / mu, where mu times the load is a
    # polynomial in mu^2: its Legendre series, exact by Gauss's rule
    mu, mu_weights = onp.polynomial.legendre.leggauss(2 * n_terms + 8)
    legendre = onp.polynomial.legendre.legvander(mu, 2 * n_terms + 4)[:, ::2]
    by_mu = mu**4 * (1 - mu**2) * onp.stack(_orthonormal(1 - mu**2, recurrence))
    series = (by_mu * mu_weights) @ legendre * (4 * onp.arange(n_terms + 3) + 1) / 2
    # q_2k'(0) = -2k q_(2k-1)(0), with q_1(0) = 1 and q_(n+1)(0) = n / (n + 1) q_(n-1)(0)
    q_odd = onp.cumprod(onp.concatenate([[1.0], onp.arange(2, 2 * n_terms + 4, 2) / onp.arange(3, 2 * n_terms + 5, 2)]))
    slopes = onp.concatenate([[-1.0], -onp.arange(2, 2 * n_terms + 5, 2) * q_odd])
    return integrals, series / slopes


def _orthonormal(x: Array, recurrence: tuple[onp.ndarray, onp.ndarray]) -> list[Array]:
    """Return the orthonormal polynomials J_n(x) of `_recurrence`, for n < the length of its coefficients."""
    a, b = recurrence

    def step(carry, coefficients):
        previous, current = carry
        a_n, b_n, b_next = coefficients
        following = ((x - a_n) * current - b_n**0.5 * previous) / b_next**0.5
        return (current, following), following

    first = 0 * x + 1 / b[0] ** 0.5
    return [first, *scan(step, (0, first), (list(a[:-1]), list(b[:-1]), list(b[1:])))[1]]


def _series(coefficients: ArrayLike, polynomials: list[Array]) -> Array:
    """Return the sum of the coefficients times the polynomials, by a `scan()`, which JAX compiles as one step."""
    return scan(lambda total, term: (total + term[0] * term[1], None), 0, (list(coefficients), polynomials))[0]


def _field(rho2: Array, z: Array, s: Array, radius: Array, coefficients: ArrayLike, load: Array) -> tuple[Array, Array]:
    """
    Return the velocities of the linearized actuator disk whose added axial velocity is `load` at the disk and twice that
    far downstream, a function of rho^2 / radius^2 only: the axial velocity, and the radial velocity divided by rho.

    Here rho2 is the squared distance from the axis, z the distance downstream of the disk, s a smooth even function of z
    that is |z| beyond a few blade depths (see `PropellerSlipstream`), and radius the radius of the disk: they
    broadcast together. With s = |z|, this is the exact linearized solution.

    The pressure is a harmonic function, odd in z, which jumps by the load across the disk and is zero on the rest of
    its plane. The velocity is that of its integral along z, Psi, which is even in z: an axial velocity of -dPsi/dz,
    plus twice the load behind the disk (where the air has passed through it), and a radial one of -dPsi/drho. In the
    oblate spheroidal coordinates of the disk, z = radius lambda mu and rho^2 = radius^2 (1 + lambda^2) (1 - mu^2),

        Psi = sum of A_k P_2k(mu) q_2k(lambda) [times radius], with the A_k from `coefficients`,

    where the P are Legendre polynomials and the q_n = i^(n+1) Q_n(i lambda) are Legendre functions of the second kind,
    which decay at infinity: q_0 = arccot(lambda), q_1 = 1 - lambda arccot(lambda), and (n + 1) q_(n+1) = n q_(n-1) - (2 n
    + 1) lambda q_n. On the disk, where lambda = 0, dPsi/dz is the load behind it and its opposite ahead, if mu times the
    load is the sum of A_k q_2k'(0) P_2k(mu). This is the method of Conway (J. Fluid Mech. 297, 1995). For the load
    (1 - rho^2 / radius^2)^(3/2), A = (-1/5, -2/7, -3/35); its field agrees with a Biot-Savart integration of the vortex
    rings of its wake to about 1e-11.
    """
    rho2, z, s = rho2 / radius**2, z / radius, s / radius  # For a disk of radius 1
    a = 1 - rho2 - s**2
    root = (a**2 + 4 * s**2) ** 0.5
    # Each of mu and lambda from the larger of mu^2 and lambda^2, which has no cancellation, as mu * lambda = s
    is_inside = a > 0
    larger = (root + np.where(is_inside, a, -a)) / 2
    mu = np.where(is_inside, larger**0.5, s / larger**0.5)
    lam = np.where(is_inside, s / larger**0.5, larger**0.5)

    ##### The q_n, to about 1e-12 of themselves: by the recurrence upwards near the disk, where rounding errors grow by
    # (lambda + (1 + lambda^2)^(1/2))^2 = e^(2 asinh(lambda)) per order, and by Miller's method, downwards, whose error
    # falls by as much per order. The first is accurate to 1e-12 while 1e-16 times its growth to the highest order is,
    # up to asinh(lambda) = log(1e-12 / 1e-16) / (2 order + 1); the second is made accurate from half of that on, with
    # enough orders above the highest. Across that overlap, a C^infinity step blends them.
    order = 2 * len(coefficients) - 2
    accuracy = 1e-12
    upper = onp.log(accuracy / onp.finfo(float).eps) / (2 * order + 1)  # Of asinh(lambda)
    lower = upper / 2
    # Miller's method by g_n = n q_n / ((2 n - 1) q_(n-1)) = c_n / (lambda + g_(n+1)), with c_n = n^2 / (4 n^2 - 1), started
    # at the fixed point of the step at the top order N. As c_n changes by about 1 / (8 n^3) per order, that start is
    # right to about 1 / (8 N^3), and Miller's error is about e^(-2 asinh(lambda) extra) / (8 (order + extra)^3) after
    # `extra` orders
    extra = 1
    while onp.exp(-2 * lower * extra) / (8 * (order + extra) ** 3) > accuracy:
        extra += 1
    lam_lower, lam_upper = onp.sinh(lower), onp.sinh(upper)
    near, far = np.where(lam < lam_upper, lam, lam_upper), np.where(lam > lam_lower, lam, lam_lower)
    # Each recurrence is a `scan()`, which JAX compiles as one step
    q_near = [np.arctan2(1 + 0 * near, near)]  # arccot, also to full relative precision far away
    q_near.append(1 - near * q_near[0])

    def upwards(carry, n):
        following = (n * carry[0] - (2 * n + 1) * near * carry[1]) / (n + 1)
        return (carry[1], following), following

    q_near.extend(scan(upwards, tuple(q_near), list(range(1, order)))[1])
    top = order + extra
    c_top = top**2 / (4 * top**2 - 1)
    g = 2 * c_top / (far + (far**2 + 4 * c_top) ** 0.5)

    def downwards(g, c):
        g = c / (far + g)
        return g, g

    gs = scan(downwards, g, [n**2 / (4 * n**2 - 1) for n in range(top, 0, -1)])[1][top - order :][::-1]  # g_1 to g_N

    def from_ratios(q, step):
        g_n, n = step
        q = g_n * ((2 * n - 1) / n * q)
        return q, q

    q_far = [np.arctan2(1 + 0 * far, far)]
    q_far.extend(scan(from_ratios, q_far[0], (gs, list(range(1, order + 1))))[1])
    weight = _step((lam - lam_lower) / (lam_upper - lam_lower))  # Of Miller's
    by_one_plus = 1 / (1 + lam**2)

    ##### The P_n(mu), upwards, which is stable for |mu| <= 1, and the slopes of the even ones, P_2k' = P_(2k-2)' + (4 k - 1)
    # P_(2k-1)
    def legendre(carry, n):
        following = ((2 * n + 1) * mu * carry[1] - n * carry[0]) / (n + 1)
        return (carry[1], following), following

    def slopes(dP, step):
        P_odd, k = step
        dP = dP + (4 * k - 1) * P_odd
        return dP, dP

    P, dP = [1 + 0 * mu, mu], [0 * mu]
    P.extend(scan(legendre, tuple(P), list(range(1, order)))[1])
    dP.extend(scan(slopes, dP[0], (P[1:order:2], list(range(1, order // 2 + 1))))[1])

    ##### The sums over the even orders 2k, with dq_n / dlambda = n (lambda q_n - q_(n-1)) / (1 + lambda^2), and dq_0 /
    # dlambda = -1 / (1 + lambda^2)
    def add_order(sums, step):  # With q_n blended from both, by Miller's weight
        A, P_2k, dP_k, q_near_odd, q_far_odd, q_near_even, q_far_even, k = step
        q_2k = q_near_even + weight * (q_far_even - q_near_even)
        dq_2k = (2 * k * by_one_plus) * (lam * q_2k - (q_near_odd + weight * (q_far_odd - q_near_odd)))
        return (sums[0] + A * P_2k * dq_2k, sums[1] + A * dP_k * q_2k), None

    q_0 = q_near[0] + weight * (q_far[0] - q_near[0])
    first = (coefficients[0] * P[0] * -by_one_plus, coefficients[0] * dP[0] * q_0)
    orders = (q_near[1::2], q_far[1::2], q_near[2::2], q_far[2::2], list(range(1, order // 2 + 1)))
    by_lambda, by_mu = scan(add_order, first, (list(coefficients[1:]), P[2::2], dP[1:], *orders))[0]
    d = lam**2 + mu**2  # Positive, as s is
    by_z = (mu * (1 + lam**2) * by_lambda + lam * (1 - mu**2) * by_mu) / d
    by_rho_over_rho = (lam * by_lambda - mu * by_mu) / d

    axial = load + z / s * (load - by_z)
    return axial, -by_rho_over_rho / radius


def _step(x: Array) -> Array:
    """
    Return 1 / (1 + exp(1 / x - 1 / (1 - x))) for 0 < x < 1, 0 below and 1 above: a step that is C^infinity, also at
    x = 0 and x = 1, where all its derivatives are zero, and symmetric about x = 1/2.
    """
    is_inside = np.logical_and(x > 0, x < 1)
    inside = np.where(is_inside, x, 0.5)  # Its exponent has finite derivatives where it is taken
    exponent = 1 / inside - 1 / (1 - inside)
    is_positive = exponent > 0
    small = np.exp(-np.where(is_positive, exponent, 0))  # Two forms of the logistic function, which can't overflow
    large = np.exp(np.where(is_positive, 0, exponent))
    logistic = np.where(is_positive, small / (1 + small), 1 / (1 + large))
    return np.where(is_inside, logistic, np.where(x >= 1, 1.0, 0.0))
