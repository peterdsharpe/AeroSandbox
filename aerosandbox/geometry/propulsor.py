from aerosandbox import AeroSandboxObject
from aerosandbox.common import _Default
from aerosandbox.geometry.fuselage import _compute_frame_from_normal
from aerosandbox.geometry._common import _as_points, square_root
from aerosandbox.numpy.typing import ArrayLike, Vectorizable
from typing import Any, Sequence, TYPE_CHECKING
import aerosandbox.numpy as np

if TYPE_CHECKING:
    from aerosandbox.geometry.parts import Frame


class Propulsor(AeroSandboxObject):
    """
    A propeller, a rotor or a jet engine, in the shape of a disk or a cylinder.
    """

    def __init__(
        self,
        name: str | None = "Untitled",
        xyz_c: np.ndarray | Sequence[float] | None = None,
        xyz_normal: np.ndarray | Sequence[float] | None = None,
        radius: float = 1.0,
        length: float = 0.0,
        color: str | tuple[float, float, float] | tuple[float, float, float, float] | None = None,
        analysis_specific_options: dict[type | str, dict[str, Any]] | None = None,
        *,
        frame: "Frame | None" = None,
        parts: Sequence | None = None,
        symmetric: bool | None = None,
    ):
        """
        Define a new propulsor object.

        Parameters
        ----------
        name : str | None
            Name of the propulsor [optional]. It can help when debugging to give each
            propulsor a sensible name.
        xyz_c : np.ndarray | Sequence[float] | None
            An array-like that represents the xyz-coordinates of the center of the propulsor
            disk (in the case of a disk-shaped propulsor, where `length == 0`), or the center
            of one end face of the cylinder (in the case of a cylinder-shaped propulsor, where
            `length > 0`). Given in geometry axes, in meters.
        xyz_normal : np.ndarray | Sequence[float] | None
            An array-like that represents the normal vector of the propulsor disk, in geometry
            axes. (Geometry axes: +x is back/aft, +y is out the right wing, +z is up.) It does
            not need to be a unit vector; it is normalized internally. Defaults to [-1, 0, 0],
            i.e., pointing in the -x direction (towards the airplane's nose). For a
            cylinder-shaped propulsor, the cylinder extends from `xyz_c` in this direction.
        radius : float
            Radius of the propulsor disk (or cylinder), in meters.
        length : float
            Length of the propulsor along its normal direction, in meters. If 0 (the default),
            the propulsor is treated as an infinitely-thin disk (e.g., an actuator disk
            representing a propeller or rotor); if positive, it is treated as a cylinder
            (e.g., roughly representing a jet engine or ducted fan).
        color : str | tuple[float, float, float] | tuple[float, float, float, float] | None
            Determines what color to use for this component when drawing the airplane.
            Optional, and for visualization purposes only. If left as None, a default color
            will be chosen at the time of drawing (usually, black). Can be any color format
            recognized by MatPlotLib, namely:

            * A RGB or RGBA tuple of floats in the interval [0, 1], e.g., (0.1, 0.2, 0.5, 0.3)

            * Case-insensitive hex RGB or RGBA string, e.g., '#0f0f0f80'

            * String representation of float value in closed interval [0, 1] for grayscale
              values, e.g., '0.8' for light gray

            * Single character shorthand notation for basic colors, e.g., 'k' -> black,
              'r' -> red

            See also: https://matplotlib.org/stable/tutorials/colors/colors.html
        analysis_specific_options : dict[type | str, dict[str, Any]] | None
            Analysis-specific options are additional constants or modeling assumptions that
            should be passed on to specific analyses and associated with this specific
            geometry object.

            This should be a dictionary where:

            * Keys are specific analysis types (typically a subclass of asb.ExplicitAnalysis
              or asb.ImplicitAnalysis), but if you decide to write your own analysis and want
              to make this key something else (like a string), that's totally fine - it's just
              a unique identifier for the specific analysis you're running.

            * Values are a dictionary of key:value pairs, where:

                * Keys are strings.

                * Values are some value you want to assign.
        frame : Frame | None
            Where the propulsor sits in its parent part, or in the airplane: see `asb.Frame`. `xyz_c` and `xyz_normal`
            are given in the axes of this frame. None (the default): at the origin of the parent, not turned.
        parts : Sequence | None
            Parts attached to the propulsor, which follow it.
        symmetric : bool | None
            Whether the propulsor also has a mirror image about the airplane's XZ plane. None (the default): as its
            parent part (a rotor on a nacelle on a symmetric wing has one), which at the root of an airplane means no.
            With `True`, `xsec_area()`, `xsec_perimeter()` and `volume()` include the mirror image, as a symmetric
            wing's measures do. The airplane's totals count each once: `airplane.propulsors` has the two as parts of
            their own.
        """
        ### Set defaults
        if xyz_c is None:
            xyz_c = np.array([0.0, 0.0, 0.0])
        if xyz_normal is None:
            xyz_normal = np.array([-1.0, 0.0, 0.0])
        if analysis_specific_options is None:
            analysis_specific_options = {}

        self.name = name
        self.xyz_c = np.array(xyz_c)
        self.xyz_normal = np.array(xyz_normal)
        self.radius = radius
        self.length = length
        self.color = color
        self.analysis_specific_options = analysis_specific_options
        self.frame = frame
        self.parts: list = list(parts or [])
        self.symmetric = symmetric

    # Objects from old files don't have these
    frame = None
    parts = ()
    symmetric = _Default(lambda self: False, compared_as_given=True)  # Not given (None): as its parent part; see `Wing.symmetric`

    def _placed(self, pose, mirror: bool, parent) -> list["Propulsor"]:
        """A copy of the propulsor in airplane axes (see `aerosandbox.geometry.parts`), and its mirror image if `mirror`."""
        from aerosandbox.geometry.parts import (
            _copy_without_tree,
            _frozen_copy,
            _put,
            _FLIP,
        )

        new = _copy_without_tree(self)
        _put(new, "symmetric", False)
        if pose is not None:
            _put(new, "xyz_c", pose.apply(new.xyz_c))
            _put(new, "xyz_normal", pose.turn(new.xyz_normal))
        if not mirror:
            return [new]
        image = _frozen_copy(new)
        _put(image, "xyz_c", image.xyz_c * _FLIP)
        _put(image, "xyz_normal", image.xyz_normal * _FLIP)
        return [new, image]

    def __repr__(self) -> str:
        return f"Propulsor '{self.name}' (xyz_c: {self.xyz_c}, radius: {self.radius})"

    def xsec_area(self) -> float:
        """
        Return the cross-sectional area of the propulsor (its disk area), in m^2; if `symmetric`, with that of its
        mirror image.

        Returns
        -------
        float
            The cross-sectional area of the propulsor. [m^2]
        """
        area = np.pi * self.radius**2
        return 2 * area if self.symmetric else area

    def xsec_perimeter(self) -> float:
        """
        Return the cross-sectional perimeter of the propulsor, in m; if `symmetric`, with that of its mirror image.

        Returns
        -------
        float
            The cross-sectional perimeter of the propulsor. [m]
        """
        perimeter = 2 * np.pi * self.radius
        return 2 * perimeter if self.symmetric else perimeter

    def volume(self) -> float:
        """
        Return the volume of the propulsor, in m^3; if `symmetric`, with that of its mirror image.

        Returns
        -------
        float
            The volume of the propulsor. [m^3]
        """
        return self.xsec_area() * self.length

    def signed_distance(
        self, points: ArrayLike, *, split_ends: bool = False
    ) -> np.ndarray:
        """
        Return how far points are from the surface: positive outside of the propulsor, and negative inside.

        Nothing is inside of a propulsor without a length. Then, this is the distance to its disk. See
        `Airplane.signed_distance()` for how to use it, and how accurate it is.

        Parameters
        ----------
        points : ArrayLike
            Points in geometry axes [m], as an array of shape (..., 3).
        split_ends : bool
            For fitting things inside: instead, an array (..., 3) of three signed distances: to the cylinder of its
            radius (its side wall, extended past its ends), and to the planes of its two ends, at `xyz_c` and at
            `length` along `xyz_normal`, each positive on the side away from the body. Inside, their maximum is the
            distance, and each is smooth at the rims. See `Wing.signed_distance()`.

        Returns
        -------
        np.ndarray
            The distances [m], as an array of shape (...), or (..., 3) with `split_ends`.
        """
        vectors = _as_points(points) - self.xyz_c
        axis = self.xyz_normal / np.linalg.norm(self.xyz_normal)
        x = np.sum(vectors * axis, axis=-1)
        r = square_root(np.maximum(np.sum(vectors**2, axis=-1) - x**2, 0))
        half_length = self.length / 2
        ### In the plane through the axis, the distance to a rectangle (a line, without a length)
        side, end = r - self.radius, np.abs(x - half_length) - half_length
        if split_ends:
            return np.stack([side, -x, x - self.length], axis=-1)
        return np.where(
            (side > 0) & (end > 0),
            square_root(np.maximum(side, 0) ** 2 + np.maximum(end, 0) ** 2),
            np.maximum(side, end),
        )

    def compute_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the local coordinate frame of the propulsor, in aircraft geometry axes.

        xg_local is aligned with the propulsor's normal vector.

        zg_local is roughly aligned with the z-axis of the aircraft geometry axes, but
        projected onto the propulsor's plane. (If the normal vector is vertical, yg_local is
        aligned with the y-axis of the aircraft geometry axes instead.)

        yg_local is the cross product of zg_local and xg_local.

        Returns
        -------
        xg_local : np.ndarray
            The x-axis of the local coordinate frame, in aircraft geometry axes.
        yg_local : np.ndarray
            The y-axis of the local coordinate frame, in aircraft geometry axes.
        zg_local : np.ndarray
            The z-axis of the local coordinate frame, in aircraft geometry axes.
        """
        return _compute_frame_from_normal(self.xyz_normal)

    def get_disk_3D_coordinates(
        self,
        theta: Vectorizable | None = None,
        l_over_length: Vectorizable | None = None,
    ) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
        """
        Sample points on the perimeter of the propulsor disk (or cylinder).

        Points are given in aircraft geometry axes.

        Parameters
        ----------
        theta : Vectorizable | None
            The angular coordinate(s) around the disk perimeter to sample, in radians. If None
            (default), uses 60 points evenly spaced around the full circle.
        l_over_length : Vectorizable | None
            The fractional position(s) along the propulsor's length (from 0 at `xyz_c` to 1 at
            the other end, along the normal direction) at which to sample. If None (default),
            uses 0 for a disk-shaped propulsor (`length == 0`), or 4 evenly-spaced stations
            for a cylinder-shaped one.

        Returns
        -------
        tuple[Vectorizable, Vectorizable, Vectorizable]
            A tuple of (x, y, z) coordinates of the sampled points, in aircraft geometry axes.
            Each element has the (broadcast) shape of `theta` and `l_over_length`.
        """
        ### Set defaults
        if theta is None:
            theta = np.linspace(0, 2 * np.pi, 60 + 1)[:-1]
        if l_over_length is None:
            if self.length == 0:
                l_over_length = 0
            else:
                l_over_length = np.linspace(0, 1, 4).reshape((1, -1))

                theta = np.array(theta).reshape((-1, 1))

        st = np.sin(np.mod(theta, 2 * np.pi))
        ct = np.cos(np.mod(theta, 2 * np.pi))

        x = l_over_length * self.length
        y = ct * self.radius
        z = st * self.radius

        xg_local, yg_local, zg_local = self.compute_frame()

        return (
            self.xyz_c[0] + x * xg_local[0] + y * yg_local[0] + z * zg_local[0],
            self.xyz_c[1] + x * xg_local[1] + y * yg_local[1] + z * zg_local[1],
            self.xyz_c[2] + x * xg_local[2] + y * yg_local[2] + z * zg_local[2],
        )

    def translate(
        self,
        xyz: np.ndarray | Sequence[float],
    ) -> "Propulsor":
        """
        Return a copy of this propulsor that has been translated by `xyz`.

        Parameters
        ----------
        xyz : np.ndarray | Sequence[float]
            The amount to translate the propulsor, in meters. Given in aircraft geometry axes,
            as with everything else.

        Returns
        -------
        Propulsor
            A copy of this propulsor, translated by `xyz`.
        """
        new_propulsor = self.copy()
        new_propulsor.xyz_c = new_propulsor.xyz_c + np.array(xyz)
        return new_propulsor


if __name__ == "__main__":
    p_disk = Propulsor(radius=3)
    p_can = Propulsor(length=1)
