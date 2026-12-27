from aerosandbox.common import AeroSandboxObject
from aerosandbox.geometry.common import _as_points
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

    * The radial profiles of u and K far downstream are sums of `n_terms` loads (1 - r^2 / R_k^2)^(3/2), with edges R_k
      at the outer edges of every few annuli, the last one at the tip: least squares by the annuli's mass flow, with the
      thrust and the torque exactly those of `BladeElementMomentum` (the fluxes of momentum and angular momentum through
      the annuli), and both zero on the axis, since the hub sheds no vorticity (no root vortex). Each load, and so the
      field, has a continuous slope everywhere, also at the slipstream's edge. Prandtl's tip loss goes as sqrt(R - r)
      towards the tip, so no such profile follows it there: the profile is too low over the outer few percent of the
      radius, and a little too high elsewhere, so that the thrust stays. So the results depend on `n_terms` (see
      there).

    * The axial and radial velocities grow from upstream to far downstream as in the linearized solution of an actuator
      disk with this load (by the method of Conway, "Analytical solutions for the actuator disk with variable radial
      distribution of load", J. Fluid Mech. 297, 1995, https://doi.org/10.1017/S0022112095003120). For each load, the
      velocities agree with a direct Biot-Savart integration of the vortex rings of its wake to 1e-11; ahead of the disk
      and beside the slipstream, the flow has no vorticity. At the disk, the added axial velocity is half that far
      downstream. An actuator disk sheds its vorticity at once, which gives the radial velocity a kink across the disk:
      here, the disk has the axial depth h of the blades (the mean of chord times sine of twist), as the distance |z|
      from it is h log(2 cosh(z / h)) throughout, which is |z| to exp(-2 |z| / h). So the velocities are smooth, and
      exact to that order beyond a few depths.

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

    * A prescribed jet in potential flow, as here, gives too much lift on a wing whose chord is large compared with the
      propeller's radius, and near static thrust: against NACA TR 1263, the vortex lattice's lift slope is within 5% up
      to Tc'' = 0.71, but 39% too high at Tc'' = 0.91 (V / (V + dV) = 0.3). See the guide on vortex lattices and lifting
      lines.

    * Accurate to about 1e-6 of the velocity at the disk within 1e4 radii of it; further away, rounding grows.

    * As in `BladeElementMomentum`, only the freestream along the axis counts for the propeller's load: its normal force
      and 1P loads at an angle of attack are neglected.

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
        n_terms: int = 10,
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
            The number of terms of the radial profiles of axial velocity and swirl, at most the number of stations;
            fewer than about half, so that each term spans several. With more, the profiles follow Prandtl's tip loss
            more closely, which has an infinite slope at the tip, so loads converge only partly: from 10 terms on, the
            lift slope of the wing of NACA TR 1263 behind its two propellers changes by less than 1%
            (`studies/PropellerSlipstream`), but with one propeller ahead of a wing, the lift that it adds and the
            rolling moment of its swirl change by up to 12% and 25% between 10 and 22 terms (the most near static
            thrust). The cost of the field grows in proportion to the number of terms.
        """
        if len(np.shape(results["thrust_per_length"])) != 1:
            raise ValueError(
                "`results` must be those of one operating point, with one value per station. For several, make a "
                "slipstream for each."
            )
        if not 1 <= n_terms <= len(results["r"]):
            raise ValueError("`n_terms` must be between 1 and the number of stations of `results`.")
        self.propeller = propeller
        self.op_point = op_point
        self.results = results
        self.n_terms = n_terms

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
        propeller = self.propeller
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
            * self.op_point.atmosphere.density()
            * results["velocity"]
            * np.sind(results["phi_deg"])
        )
        n_blades = propeller.n_blades
        disk_velocity = n_blades * results["thrust_per_length"] / mass_flow_per_radius / 2
        angular_momentum = n_blades * results["torque_per_length"] / mass_flow_per_radius

        ##### The radial profiles: sums of the loads (1 - r^2 / R_k^2)^(3/2), with edges R_k at the outer edges of every
        # few annuli, the last at the tip. Least squares by the annuli's mass flow, with the fluxes of momentum and of angular
        # momentum (the thrust and the torque) exactly those of the annuli. With the hub losses, the load and the
        # circulation of the blades vanish at the hub, and inside it nothing sheds vorticity: both are zero on the axis
        # (there is no root vortex).
        last_stations = np.round((np.arange(self.n_terms) + 1) * n_stations / self.n_terms).astype(int) - 1
        edges = outer_edges[last_stations]
        loads = np.maximum(1 - (np.reshape(r, (-1, 1)) / edges) ** 2, 0) ** 1.5
        weights = mass_flow_per_radius * widths
        flux = np.reshape(weights @ loads, (1, -1))

        def fit(values, constraints, targets):
            n = constraints.shape[0]
            system = np.concatenate(
                [
                    np.concatenate(
                        [loads.T @ (np.reshape(weights, (-1, 1)) * loads), constraints.T], axis=1
                    ),
                    np.concatenate([constraints, np.zeros((n, n))], axis=1),
                ],
                axis=0,
            )
            right_side = np.concatenate([loads.T @ (weights * values), targets])
            return np.linalg.solve(system, right_side)[: self.n_terms]

        on_the_axis = np.concatenate([flux, np.ones((1, self.n_terms))], axis=0)
        axial_terms, swirl_terms = (
            fit(values, on_the_axis, np.concatenate([np.reshape(weights @ values, (1,)), np.zeros(1)]))
            for values in (disk_velocity, angular_momentum)
        )
        mean_disk_velocity = np.sum(axial_terms * 0.4 * edges**2) / tip_radius**2
        depth = np.sum(results["chord"] * np.sind(results["twist_deg"]) * widths) / np.sum(widths)

        ##### The propeller's axes, and the freestream
        axis = -propeller.xyz_normal / np.linalg.norm(propeller.xyz_normal)  # Downstream
        u, v, w = self.op_point.convert_axes(-1, 0, 0, from_axes="wind", to_axes="geometry")
        freestream = self.op_point.velocity * np.stack([u, v, w])  # Of the air, relative to the airplane
        axial_freestream = np.sum(freestream * axis)
        disk_speed = axial_freestream + mean_disk_velocity
        skew = (freestream - axial_freestream * axis) / disk_speed  # Coleman's tan(chi), as a vector in the disk

        ##### Each point, relative to the slipstream's axis
        vectors = _as_points(points) - np.array(propeller.xyz_c)
        z = np.sum(vectors * axis, axis=-1)[..., None]
        offsets = vectors - z * axis - z * skew  # From the skewed axis, in the disk's plane
        r2 = np.sum(offsets**2, axis=-1)[..., None]
        contraction2 = disk_speed / (
            disk_speed + mean_disk_velocity * z / (z**2 + tip_radius**2) ** 0.5
        )  # Of the radius of the stream tubes, squared
        rho2 = r2 / contraction2  # Radius at the disk of the stream tube through the point, squared

        # Smoothly over the blade's axial depth: s is |z| beyond a few depths, to exp(-2 |z| / depth)
        smooth_distance = np.softmax(z, -z, softness=depth)
        axial, radial = _cap(rho2, z, smooth_distance, edges)
        onset = (1 + z / smooth_distance) / 2  # Of the swirl
        # The swirl is K / r along each stream tube, with K = sum of swirl_terms * load: with a sum of the terms of zero,
        # K / r^2 = sum of swirl_terms * (load - 1) / rho^2 / contraction^2, smooth on the axis.
        swirl = (
            np.sum(swirl_terms * _load_minus_one_over_x(rho2 / edges**2) / edges**2, axis=-1)[..., None]
            * onset
            / contraction2
        )

        sense = 1 if propeller.rotation == "right" else -1
        normal = -axis
        return (
            np.sum(axial_terms * axial, axis=-1)[..., None] * axis
            + np.sum(axial_terms * radial, axis=-1)[..., None] * offsets / contraction2**0.5
            + sense * swirl * np.cross(normal, offsets)
        )


def _load_minus_one_over_x(x: Array) -> Array:
    """Return ((1 - x)^(3/2) - 1) / x for x < 1, and -1 / x beyond: a C^1 function, also at x = 0 and x = 1."""
    is_inside = x < 1
    a = np.where(is_inside, 1 - x, 1)  # Its square root has finite derivatives where it is taken
    root = a**0.5
    return np.where(is_inside, -(a + root + 1) / (root + 1), -1 / np.where(is_inside, 1, x))


def _cap(rho2: Array, z: Array, s: Array, radius: Array) -> tuple[Array, Array]:
    """
    Return the velocities of the linearized actuator disk whose added axial velocity far downstream is 2 (1 - rho^2 /
    radius^2)^(3/2): the axial velocity, and the radial velocity divided by rho.

    Here rho2 is the squared distance from the axis, z the distance downstream of the disk, s a smooth even function of z
    that is |z| beyond a few blade depths (see `PropellerSlipstream`), and radius the radius of the disk: they
    broadcast together. With s = |z|, this is the exact linearized solution.

    The pressure is a harmonic function, odd in z, which jumps by the load across the disk and is zero on the rest of
    its plane. The velocity is that of its integral along z, Psi, which is even in z: an axial velocity of -dPsi/dz,
    plus twice the load behind the disk (where the air has passed through it), and a radial one of -dPsi/drho. In the
    oblate spheroidal coordinates of the disk, z = radius lambda mu and rho^2 = radius^2 (1 + lambda^2) (1 - mu^2),

        Psi = -(1/5) q0(lambda) - (2/7) P2(mu) q2(lambda) - (3/35) P4(mu) q4(lambda) [times radius],

    where the P are Legendre polynomials and the q are Legendre functions of the second kind of i lambda, which decay
    at infinity: q0 = arccot(lambda), q2 = (3 lambda^2 + 1) / 2 arccot(lambda) - 3 lambda / 2, and q4 = (35 lambda^4 +
    30 lambda^2 + 3) / 8 arccot(lambda) - 35 lambda^3 / 8 - 55 lambda / 24. On the disk, where lambda = 0, dPsi/dz is
    (1 - rho^2 / radius^2)^(3/2) behind and its opposite ahead. This is the method of Conway (J. Fluid Mech. 297, 1995),
    for this load; it agrees with a Biot-Savart integration of the vortex rings of its wake to 1e-8.
    """
    rho2, z, s = rho2 / radius**2, z / radius, s / radius  # For a disk of radius 1
    a = 1 - rho2 - s**2
    root = (a**2 + 4 * s**2) ** 0.5
    # Each of mu and lambda from the larger of mu^2 and lambda^2, which has no cancellation, as mu * lambda = s
    is_inside = a > 0
    larger = (root + np.where(is_inside, a, -a)) / 2
    mu = np.where(is_inside, larger**0.5, s / larger**0.5)
    lam = np.where(is_inside, s / larger**0.5, larger**0.5)

    arccot = np.arctan2(1 + 0 * lam, lam)  # To full relative precision, also far away
    l2, m2 = lam**2, mu**2
    q0, dq0 = arccot, -1 / (1 + l2)
    q2 = (3 * l2 + 1) / 2 * arccot - 1.5 * lam
    dq2 = 3 * lam * arccot - (3 * l2 + 1) / (2 * (1 + l2)) - 1.5
    q4 = (35 * l2**2 + 30 * l2 + 3) / 8 * arccot - 35 / 8 * lam * l2 - 55 / 24 * lam
    dq4 = (
        (35 * l2 + 15) / 2 * lam * arccot
        - (35 * l2**2 + 30 * l2 + 3) / (8 * (1 + l2))
        - 105 / 8 * l2
        - 55 / 24
    )
    P2, dP2 = (3 * m2 - 1) / 2, 3 * mu
    P4, dP4 = (35 * m2**2 - 30 * m2 + 3) / 8, (35 * m2 - 15) / 2 * mu
    by_lambda = -(dq0 / 5 + 2 / 7 * P2 * dq2 + 3 / 35 * P4 * dq4)
    by_mu = -(2 / 7 * dP2 * q2 + 3 / 35 * dP4 * q4)
    d = l2 + m2  # Positive, as s is
    by_z = (mu * (1 + l2) * by_lambda + lam * (1 - m2) * by_mu) / d
    by_rho_over_rho = (lam * by_lambda - mu * by_mu) / d

    load = np.maximum(1 - rho2, 0) ** 1.5  # Its value and slope are zero at the edge, from both sides
    axial = load + z / s * (load - by_z)
    return axial, -by_rho_over_rho / radius
