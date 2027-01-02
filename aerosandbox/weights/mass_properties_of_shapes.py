"""Compute mass properties of simple geometric shapes."""

from typing import Any, Callable, Sequence

import aerosandbox.numpy as np
from aerosandbox.common import _vector_components
from aerosandbox.numpy.typing import PointLike, Scalar, Vectorizable
from aerosandbox.weights.mass_properties import MassProperties

"""
Most of these relations are taken from:
https://en.wikipedia.org/wiki/List_of_moments_of_inertia
"""


def mass_properties_from_radius_of_gyration(
    mass: float,
    x_cg: float = 0,
    y_cg: float = 0,
    z_cg: float = 0,
    radius_of_gyration_x: float = 0,
    radius_of_gyration_y: float = 0,
    radius_of_gyration_z: float = 0,
) -> MassProperties:
    """
    Return the mass properties of an object, given its radius of gyration.

    It's assumed that the principle axes of the inertia tensor are aligned with the coordinate
    axes.

    This is a shorthand convenience function for common usage of the MassProperties constructor.
    For more detailed use, use the MassProperties object directly.

    Parameters
    ----------
    mass : float
        Mass [kg].
    x_cg : float
        x-position of the center of gravity [m].
    y_cg : float
        y-position of the center of gravity [m].
    z_cg : float
        z-position of the center of gravity [m].
    radius_of_gyration_x : float
        Radius of gyration along the x-axis, about the center of gravity [m].
    radius_of_gyration_y : float
        Radius of gyration along the y-axis, about the center of gravity [m].
    radius_of_gyration_z : float
        Radius of gyration along the z-axis, about the center of gravity [m].

    Returns
    -------
    MassProperties
        MassProperties object.
    """
    return MassProperties(
        mass=mass,
        x_cg=x_cg,
        y_cg=y_cg,
        z_cg=z_cg,
        Ixx=mass * radius_of_gyration_x**2,
        Iyy=mass * radius_of_gyration_y**2,
        Izz=mass * radius_of_gyration_z**2,
        Ixy=0,
        Iyz=0,
        Ixz=0,
    )


def mass_properties_of_ellipsoid(
    mass: float,
    radius_x: float,
    radius_y: float,
    radius_z: float,
) -> MassProperties:
    """
    Return the mass properties of an ellipsoid centered on the origin.

    Parameters
    ----------
    mass : float
        Mass [kg].
    radius_x : float
        Radius along the x-axis [m].
    radius_y : float
        Radius along the y-axis [m].
    radius_z : float
        Radius along the z-axis [m].

    Returns
    -------
    MassProperties
        MassProperties object.
    """
    return MassProperties(
        mass=mass,
        x_cg=0,
        y_cg=0,
        z_cg=0,
        Ixx=0.2 * mass * (radius_y**2 + radius_z**2),
        Iyy=0.2 * mass * (radius_z**2 + radius_x**2),
        Izz=0.2 * mass * (radius_x**2 + radius_y**2),
        Ixy=0,
        Iyz=0,
        Ixz=0,
    )


def mass_properties_of_sphere(
    mass: float,
    radius: float,
) -> MassProperties:
    """
    Return the mass properties of a sphere centered on the origin.

    Parameters
    ----------
    mass : float
        Mass [kg].
    radius : float
        Radius [m].

    Returns
    -------
    MassProperties
        MassProperties object.
    """
    return mass_properties_of_ellipsoid(
        mass=mass, radius_x=radius, radius_y=radius, radius_z=radius
    )


def mass_properties_of_rectangular_prism(
    mass: float,
    length_x: float,
    length_y: float,
    length_z: float,
) -> MassProperties:
    """
    Return the mass properties of a rectangular prism centered on the origin.

    Parameters
    ----------
    mass : float
        Mass [kg].
    length_x : float
        Side length along the x-axis [m].
    length_y : float
        Side length along the y-axis [m].
    length_z : float
        Side length along the z-axis [m].

    Returns
    -------
    MassProperties
        MassProperties object.
    """
    return MassProperties(
        mass=mass,
        x_cg=0,
        y_cg=0,
        z_cg=0,
        Ixx=1 / 12 * mass * (length_y**2 + length_z**2),
        Iyy=1 / 12 * mass * (length_z**2 + length_x**2),
        Izz=1 / 12 * mass * (length_x**2 + length_y**2),
        Ixy=0,
        Iyz=0,
        Ixz=0,
    )


def mass_properties_of_cube(
    mass: float,
    side_length: float,
) -> MassProperties:
    """
    Return the mass properties of a cube centered on the origin.

    Parameters
    ----------
    mass : float
        Mass [kg].
    side_length : float
        Side length of the cube [m].

    Returns
    -------
    MassProperties
        MassProperties object.
    """
    return mass_properties_of_rectangular_prism(
        mass=mass,
        length_x=side_length,
        length_y=side_length,
        length_z=side_length,
    )


def mass_properties_of_rod(
    mass: Vectorizable,
    start: PointLike,
    end: PointLike,
) -> MassProperties:
    """
    Return the mass properties of a thin, straight rod of uniform density between two points.

    It has no inertia about its own axis.

    Parameters
    ----------
    mass : Vectorizable
        Mass [kg].
    start : PointLike
        One end of the rod [m]: a list [x, y, z], whose x, y and z are numbers or arrays of a batch, or an array of
        shape `(..., 3)`, whose leading axes are a batch of rods.
    end : PointLike
        The other end of the rod, in the same way [m].

    Returns
    -------
    MassProperties
        MassProperties object.
    """
    start, end = (_vector_components(p, name, rows_in_version_4=False) for p, name in ((start, "start"), (end, "end")))
    d = [end[i] - start[i] for i in range(3)]
    length_squared = d[0] ** 2 + d[1] ** 2 + d[2] ** 2

    def inertia(i: int, j: int) -> Vectorizable:
        """Of a rod about its center: m / 12 * (L^2 * delta_ij - d_i * d_j)."""
        return mass / 12 * ((length_squared if i == j else 0) - d[i] * d[j])

    return MassProperties(
        mass=mass,
        x_cg=(start[0] + end[0]) / 2,
        y_cg=(start[1] + end[1]) / 2,
        z_cg=(start[2] + end[2]) / 2,
        Ixx=inertia(0, 0),
        Iyy=inertia(1, 1),
        Izz=inertia(2, 2),
        Ixy=inertia(0, 1),
        Iyz=inertia(1, 2),
        Ixz=inertia(0, 2),
    )


def _mass_properties_of_loft(
    outlines: Sequence[np.ndarray],
    center_line: Sequence[np.ndarray] | np.ndarray,
    density: Scalar,
    areal_density: Scalar,
    linear_density: Scalar,
    name: str,
    volume_moments: tuple[Sequence, Any] | None = None,
) -> MassProperties:
    """
    Return the mass properties of a body that is lofted linearly between cross-sections.

    A straight line connects each point of an outline to the same point of the next outline, and
    straight edges connect the points of an outline. So each piece of the skin is a bilinear patch.
    For such patches, the integrals over the volume are exact, as the volume integral of a
    homogeneous polynomial f of degree k is, by the divergence theorem, the integral of
    f * dot(r, n) / (3 + k) over the surface, and the integrand is a polynomial of at most degree 4
    in each direction. The integrals over the skin are exact for flat patches, and very accurate for
    twisted ones.

    Parameters
    ----------
    outlines : Sequence[np.ndarray]
        The outline of each cross-section, as an N x 3 array of points [m]. All have the same number
        of points. The last point connects to the first one.
    center_line : Sequence[np.ndarray] | np.ndarray
        A point for each cross-section [m]. The linear density applies to the line through them.
    density : Scalar
        Mass per volume of the inside [kg/m^3].
    areal_density : Scalar
        Mass per area of the skin between the cross-sections [kg/m^2].
    linear_density : Scalar
        Mass per length of the center line [kg/m].
    name : str
        What to call the body in error messages.
    volume_moments : tuple[Sequence, Any] | None
        The integrals of 1, x, y, z, x^2, y^2, z^2, xy, yz, xz over the volume, relative to `center_line[0]`, of either
        sign, and the sum of the absolute values of the volume's parts, in place of those of the outlines, which then
        give only the skin (for outlines that stand for curves, whose volume has a closed form).

    Returns
    -------
    MassProperties
        The mass properties of the body.
    """
    if len(outlines) < 2:
        raise ValueError(f"{name} needs at least 2 cross-sections to have a mass.")

    # All positions are relative to a point on the body, to keep round-off small.
    origin = center_line[0]

    # Gauss-Legendre quadrature with 3 points is exact for polynomials up to degree 5
    nodes = [0.5 - 0.15**0.5, 0.5, 0.5 + 0.15**0.5]
    weights = np.array([5, 8, 5]) / 18

    def moments(xyz):
        """The polynomials to integrate, to get the mass, the center of gravity and the inertia."""
        x, y, z = xyz
        return [1, x, y, z, x * x, y * y, z * z, x * y, y * z, x * z]

    if np.is_number(density) and np.all(density == 0):  # No volume to integrate
        volume_moments = ([0.0] * 10, 0.0)
    has_skin = not (np.is_number(areal_density) and np.all(areal_density == 0))
    if volume_moments is not None and not has_skin:  # Nothing of the points
        volume_integrals, volume_scale = volume_moments
        skin_moments = [0.0] * 10
    else:
        volume_integrals, volume_scale, skin_moments = _loft_integrals_of_points(outlines, origin, moments, volume_moments)

    line_moments = [0.0] * 10
    if np.is_number(linear_density) and np.all(linear_density == 0):  # No line to integrate
        center_line = center_line[:1]
    for a, b in zip(center_line[:-1], center_line[1:]):
        length = (np.dot(b - a, b - a) + 1e-30) ** 0.5
        for s, weight in zip(nodes, weights):
            position = [(1 - s) * a[i] + s * b[i] - origin[i] for i in range(3)]
            for i, moment in enumerate(moments(position)):
                line_moments[i] += weight * length * moment

    # The volume is positive, no matter in which direction the outlines and cross-sections run.
    sign = np.where(volume_integrals[0] < 0, -1, 1)

    mass, *first_moments, xx, yy, zz, xy, yz, xz = [
        density * sign * v + areal_density * a + linear_density * l
        for v, a, l in zip(volume_integrals, skin_moments, line_moments)
    ]
    # What the mass would be if no parts of the volume integral canceled, as they do for a flat plate
    mass_scale = (
        density * volume_scale
        + areal_density * skin_moments[0]
        + linear_density * line_moments[0]
    )
    if not np.is_symbolic(mass) and np.any(np.abs(mass) <= 1e-12 * np.abs(mass_scale)):
        raise ValueError(
            f"{name} has a mass of zero, and so no center of gravity. Give a nonzero `density` "
            "(if it has a volume), `areal_density`, or `linear_density`."
        )
    return _mass_properties_from_moments([mass, *first_moments, xx, yy, zz, xy, yz, xz], origin)


def _loft_integrals_of_points(outlines: Sequence, origin, moments: Callable, volume_moments: tuple | None) -> tuple:
    """
    For `_mass_properties_of_loft()`, from the points of the outlines: the volume integrals and their scale (or those
    of `volume_moments`), and the integrals over the skin.
    """
    nodes = [0.5 - 0.15**0.5, 0.5, 0.5 + 0.15**0.5]
    weights = np.array([5, 8, 5]) / 18

    # The position r at the quadrature points of all patches, and its derivatives along the edges of
    # the outlines (r_t) and from one cross-section to the next (r_s): each an array (xyz, point, section).
    points = np.transpose(np.stack(outlines), (2, 1, 0))  # (xyz, point, xsec)
    points = np.concatenate([points, points[:, :1]], axis=1) - np.reshape(origin, (3, 1, 1))
    # At both ends, an extra section shrinks to a point; these are the flat ends that close
    # the volume. Of the skin alone, not.
    ends = [] if volume_moments is not None else [
        0 * points[:, :, :1] + points[:, :1, :1], 0 * points[:, :, -1:] + points[:, :1, -1:]
    ]
    points = np.concatenate([*ends[:1], points, *ends[1:]], axis=2)

    a, b = points[:, :-1, :], points[:, 1:, :]
    edges = np.concatenate([(1 - t) * a + t * b for t in nodes], axis=1)
    edges_t = np.concatenate([b - a] * 3, axis=1)

    def between_sections(x):
        return np.concatenate(
            [(1 - s) * x[:, :, :-1] + s * x[:, :, 1:] for s in nodes], axis=2
        )

    r, r_t = ([x[i] for i in range(3)] for x in (between_sections(edges), between_sections(edges_t)))
    r_s = np.concatenate([edges[:, :, 1:] - edges[:, :, :-1]] * 3, axis=2)
    r_s = [r_s[i] for i in range(3)]

    is_skin = np.ones(len(outlines) - 1 + len(ends))
    if ends:
        is_skin[[0, -1]] = 0  # The flat ends
    volume_weights = np.outer(
        np.repeat(weights, np.shape(a)[1]),
        np.repeat(weights, len(is_skin)),
    )
    skin_weights = volume_weights * np.tile(is_skin, 3)

    normal = np.cross(r_s, r_t, manual=True)  # Its length is the area
    # The small number keeps the derivatives finite where a patch has no area.
    area = skin_weights * (np.dot(normal, normal, manual=True) + 1e-30) ** 0.5

    if volume_moments is None:
        volume = volume_weights * np.dot(r, normal, manual=True)
        volume_scale = np.sum(np.abs(volume))
        volume_integrals = [
            np.sum(volume * moment) / (3 + degree)
            for moment, degree in zip(moments(r), [0, 1, 1, 1, 2, 2, 2, 2, 2, 2])
        ]
    else:
        volume_integrals, volume_scale = volume_moments
    skin_moments = [np.sum(area * moment) for moment in moments(r)]
    return volume_integrals, volume_scale, skin_moments


def _moments_of_polyline(points: Any) -> list:
    """
    The integrals of 1, x, y, z, x^2, y^2, z^2, xy, yz, xz along the straight segments between consecutive points (an
    array (n, 3)), exactly: along a segment from a to b of length L, those of x_i and x_i x_j are L (a_i + b_i) / 2 and
    L (2 a_i a_j + a_i b_j + b_i a_j + 2 b_i b_j) / 6.
    """
    a, b = points[:-1], points[1:]
    d = b - a
    length = (np.sum(d * d, axis=1) + 1e-30) ** 0.5  # The small number keeps the derivatives finite at no length

    def second(i: int, j: int) -> Any:
        return np.sum(length * (2 * a[:, i] * a[:, j] + a[:, i] * b[:, j] + b[:, i] * a[:, j] + 2 * b[:, i] * b[:, j])) / 6

    return [
        np.sum(length), *(np.sum(length * (a[:, i] + b[:, i])) / 2 for i in range(3)),
        second(0, 0), second(1, 1), second(2, 2), second(0, 1), second(1, 2), second(0, 2),
    ]


def _mass_properties_from_moments(moments: Sequence, origin) -> MassProperties:
    """
    The mass properties of a body from the integrals of the density times 1, x, y, z, x^2, y^2, z^2, xy, yz, xz over
    it, with (x, y, z) relative to the point `origin`.
    """
    mass, *first_moments, xx, yy, zz, xy, yz, xz = moments
    x, y, z = [first_moment / mass for first_moment in first_moments]

    return MassProperties(
        mass=mass,
        x_cg=origin[0] + x,
        y_cg=origin[1] + y,
        z_cg=origin[2] + z,
        Ixx=yy + zz - mass * (y**2 + z**2),
        Iyy=xx + zz - mass * (x**2 + z**2),
        Izz=xx + yy - mass * (x**2 + y**2),
        Ixy=mass * x * y - xy,
        Iyz=mass * y * z - yz,
        Ixz=mass * x * z - xz,
    )


def _with_mirror_image(mass_props: MassProperties) -> MassProperties:
    """The mass properties of a body and of its mirror image about the XZ plane: of a part with `symmetric=True`."""
    image = mass_props.copy()
    image.y_cg = -image.y_cg
    image.Ixy = -image.Ixy
    image.Iyz = -image.Iyz
    return mass_props + image
