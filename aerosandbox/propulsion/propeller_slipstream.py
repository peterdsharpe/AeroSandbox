from aerosandbox.common import AeroSandboxObject
from aerosandbox.geometry.common import _as_points, nonzero, square_root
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

    * At each station of the blade, the annulus that it sweeps takes the mean axial velocity and swirl of blade element
      momentum theory: far behind the disk, the added axial velocity is u = B T' / m' and the swirl is K / r, with K = B
      Q' / m', where B is the number of blades, T' and Q' are the thrust and the torque of a blade per unit length, and
      m' = 2 pi r rho Va is the mass flow per unit radius. These include Prandtl's tip and hub losses, so the slipstream's
      edge is soft. They are the momentum balance of `BladeElementMomentum`, so its thrust and torque are the fluxes of
      momentum and angular momentum through the annuli far behind the disk.

    * The axial and radial velocities grow from upstream to far downstream as in the linearized solution of an actuator
      disk with an elliptic load (Conway, "Analytical solutions for the actuator disk with variable radial distribution of
      load", J. Fluid Mech. 297, 1995, https://doi.org/10.1017/S0022112095003120). The far-wake profile is a sum of such
      elliptic caps, one for each station, whose edges are at the outer edges of the annuli: the sum matches each station
      exactly. With one cap, the velocities agree with a direct Biot-Savart integration of its vortex rings to 1e-12;
      ahead of the disk and beside the slipstream, the flow has no vorticity. At the disk, the added axial velocity is half
      that far downstream.

    * The slipstream contracts by the momentum theory of a uniform disk, with the mean axial velocity at the disk (Veldhuis,
      "Propeller wing aerodynamic interference", PhD thesis, TU Delft, 2005,
      https://resolver.tudelft.nl/uuid:8ffbde9c-b483-40de-90e0-97095202fbe3): its radius far downstream is R / sqrt(2) in
      hover. All stream tubes contract by the same ratio, which is right for a uniform load only.

    * The swirl is K / r along each stream tube, so the angular momentum stays. It starts at the disk over the axial depth
      of each blade section (chord times sine of twist), and has a viscous core of the radius of the hub on the axis, for
      the root vortex.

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
      propeller's radius. See the guide on vortex lattices and lifting lines for a comparison with wind tunnel data.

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

    def __init__(
        self,
        propeller: Propeller,
        op_point: OperatingPoint,
        results: dict[str, Vectorizable],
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
        """
        if len(np.shape(results["thrust_per_length"])) != 1:
            raise ValueError(
                "`results` must be those of one operating point, with one value per station. For several, make a "
                "slipstream for each."
            )
        self.propeller = propeller
        self.op_point = op_point
        self.results = results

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

        ##### The outer edges of the annuli, the edges of the caps: the stations are in the middle of equal parts
        n_sections = len(propeller.xsecs) - 1
        resolution = n_stations // n_sections
        stations = np.arange(n_stations)
        section = stations // resolution
        fraction = (stations % resolution + 1) / resolution
        interpolate = np.zeros((n_stations, n_sections + 1))
        interpolate[stations, section] = 1 - fraction
        interpolate[stations, section + 1] = fraction
        edges = interpolate @ np.array([xsec.radius for xsec in propeller.xsecs])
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

        # Caps: cap k is sqrt(1 - r^2 / edge_k^2) inside its edge. Station i is inside caps i and beyond.
        inside = stations[:, None] <= stations[None, :]
        caps = np.where(
            inside,
            np.where(inside, 1 - (np.reshape(r, (-1, 1)) / edges) ** 2, 1) ** 0.5,
            0,
        )
        axial_caps = np.linalg.solve(caps, disk_velocity)
        swirl_caps = np.linalg.solve(caps, angular_momentum)
        mean_disk_velocity = np.sum(axial_caps * 2 / 3 * edges**2) / tip_radius**2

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

        axial, radial = _elliptic_caps(rho2, z, edges)
        depth = results["chord"] * np.sind(results["twist_deg"])
        onset = (1 + z / (z**2 + depth**2) ** 0.5) / 2  # Where the swirl starts, at each cap
        swirl = np.sum(
            swirl_caps * onset * square_root(np.maximum(1 - rho2 / edges**2, 0)),
            axis=-1,
        )[..., None]  # Angular momentum K of the stream tube

        sense = 1 if propeller.rotation == "right" else -1
        normal = -axis
        return (
            np.sum(axial_caps * axial, axis=-1)[..., None] * axis
            + np.sum(axial_caps * radial, axis=-1)[..., None] * offsets / contraction2**0.5
            + sense * swirl * np.cross(normal, offsets) / (r2**2 + hub_radius**4) ** 0.5
        )


def _elliptic_caps(rho2: Array, z: Array, radius: Array) -> tuple[Array, Array]:
    """
    Return the velocities of Conway's linearized actuator disk with an elliptic load, which adds 2 sqrt(1 - rho^2 /
    radius^2) to the axial velocity far downstream: the axial velocity, and the radial velocity divided by rho.

    Here rho2 is the squared distance from the axis, z the distance downstream of the disk, and radius the radius of the
    disk: they broadcast together. In the oblate spheroidal coordinates mu and lambda of the disk,

        axial = mu0 + (z / radius) arccot(lambda) + sign(z) (mu0 - mu), with mu0 = sqrt(1 - rho^2 / radius^2) inside
        radial / rho = (lambda / (1 + lambda^2) - arccot(lambda)) / (2 radius)

    as in Conway (1995), quoted by Resende et al. (ICAS 2022-0889, Eqs. 6 to 12) and checked here against a Biot-Savart
    integration. The radial velocity is their (|z| / 2 rho) (1 / mu - mu) - (rho / 2 radius) arccot(lambda), with |z| /
    mu = radius * lambda. Each of mu and lambda comes from the larger of mu^2 and lambda^2, which has no cancellation:
    inside the sphere through the disk's edge, mu; outside, lambda. The formulas hold at the disk (z = 0, where the
    velocity is continuous, with a continuous first derivative), on the axis, and beside the disk. At the disk's edge
    itself, they give the limits of the velocity, which are finite, but its derivatives are infinite there.
    """
    a = radius**2 - rho2 - z**2
    is_inside = a > 0  # The sphere through the disk's edge
    larger = (
        square_root(a**2 + 4 * radius**2 * z**2) + np.where(is_inside, a, -a)
    ) / (2 * radius**2)
    q = square_root(larger)  # Zero only at the disk's edge, where so is z
    smaller = np.abs(z) / (radius * nonzero(q))  # As mu * lambda = |z| / radius
    lam = np.where(is_inside, smaller, q)
    arccot = np.pi / 2 - np.arctan(lam)
    mu0 = square_root(np.maximum(1 - rho2 / radius**2, 0))

    # Inside the sphere, mu = q: sign(z) (mu0 - mu) = -sign(z) (mu^2 - mu0^2) / (mu + mu0), with mu^2 - mu0^2 =
    # (rho^2 / radius^2) lambda^2 / (1 + lambda^2). Outside, sign(z) mu = z / (radius lambda).
    axial = np.where(
        is_inside,
        mu0
        - rho2 / radius**2 * z * np.abs(z) / (radius**2 * nonzero(larger) * (1 + lam**2) * nonzero(q + mu0)),
        np.where(z > 0, 2 * mu0, 0) - z / (radius * nonzero(q)),
    ) + z / radius * arccot
    radial = (lam / (1 + lam**2) - arccot) / (2 * radius)
    return axial, radial
