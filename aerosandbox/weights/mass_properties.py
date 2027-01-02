from aerosandbox._files import _to_write
import aerosandbox.numpy as np
from aerosandbox.common import AeroSandboxObject, _user_stacklevel
from pathlib import Path
from typing import Any, Iterator, Mapping, TYPE_CHECKING
from aerosandbox.tools.string_formatting import trim_string
from aerosandbox.numpy.typing import Array, Vectorizable

if TYPE_CHECKING:
    from aerosandbox.geometry.airfoil import Airfoil


def _matrix(rows: list[list[Vectorizable]]) -> Array:
    """A matrix of 3 x 3 elements that are numbers or arrays of a batch: shape (..., 3, 3), the batch first."""
    elements = np.broadcast_arrays(*rows[0], *rows[1], *rows[2])
    return np.reshape(np.stack(elements, axis=-1), (*np.shape(elements[0]), 3, 3))


class MassProperties(AeroSandboxObject):
    """
    The mass, center of gravity and inertia tensor of a rigid 3D object.

    Add the parts of an airplane with `+` or `sum(parts)`. With arrays, `mass_props[i]` is one of them.

    Notes
    -----
    This class uses the standard mathematical definition of the inertia tensor, which is
    different from the alternative definition used by some CAD and CAE applications (such as
    SolidWorks, NX, etc.). These differ by a sign flip in the products of inertia.

    Specifically, we define the inertia tensor using the standard convention:

            [ I11  I12  I13 ]   [ Ixx  Ixy  Ixz ]   [sum(m*(y^2+z^2))  -sum(m*x*y)      -sum(m*x*z)      ]
        I = [ I21  I22  I23 ] = [ Ixy  Iyy  Iyz ] = [-sum(m*x*y)       sum(m*(x^2+z^2)) -sum(m*y*z)      ]
            [ I31  I32  I33 ]   [ Ixz  Iyz  Izz ]   [-sum(m*x*z)       -sum(m*y*z)       sum(m*(x^2+y^2))]

    Whereas SolidWorks, NX, etc. define the inertia tensor as:

            [ I11  I12  I13 ]   [ Ixx -Ixy -Ixz ]   [sum(m*(y^2+z^2))  -sum(m*x*y)      -sum(m*x*z)      ]
        I = [ I21  I22  I23 ] = [-Ixy  Iyy -Iyz ] = [-sum(m*x*y)       sum(m*(x^2+z^2)) -sum(m*y*z)      ]
            [ I31  I32  I33 ]   [-Ixz -Iyz  Izz ]   [-sum(m*x*z)       -sum(m*y*z)       sum(m*(x^2+y^2))]

    See also: https://en.wikipedia.org/wiki/Moment_of_inertia#Inertia_tensor
    """

    mass: Vectorizable
    x_cg: Vectorizable
    y_cg: Vectorizable
    z_cg: Vectorizable
    Ixx: Vectorizable
    Iyy: Vectorizable
    Izz: Vectorizable
    Ixy: Vectorizable
    Iyz: Vectorizable
    Ixz: Vectorizable

    def __init__(
        self,
        mass: Vectorizable | None = None,
        x_cg: Vectorizable = 0.0,
        y_cg: Vectorizable = 0.0,
        z_cg: Vectorizable = 0.0,
        Ixx: Vectorizable = 0.0,
        Iyy: Vectorizable = 0.0,
        Izz: Vectorizable = 0.0,
        Ixy: Vectorizable = 0.0,
        Iyz: Vectorizable = 0.0,
        Ixz: Vectorizable = 0.0,
    ):
        """
        Initialize a new MassProperties object.

        Axes can be given in any convenient axes system, as long as mass properties are not
        combined across different axis systems. For aircraft design, the most common axis system
        is typically geometry axes (x-positive aft, y-positive out the right wingtip, z-positive
        upwards).

        Parameters
        ----------
        mass : Vectorizable | None
            Mass of the component [kg]. Without it, 0: `MassProperties()` is nothing, as the start of a sum; with a
            position or inertia but no mass, it warns.
        x_cg : Vectorizable
            X-location of the center of gravity of the component [m].
        y_cg : Vectorizable
            Y-location of the center of gravity of the component [m].
        z_cg : Vectorizable
            Z-location of the center of gravity of the component [m].
        Ixx : Vectorizable
            Respective component of the inertia tensor, as measured about the component's center
            of mass. 0 if this is a point mass.
        Iyy : Vectorizable
            Respective component of the inertia tensor, as measured about the component's center
            of mass. 0 if this is a point mass.
        Izz : Vectorizable
            Respective component of the inertia tensor, as measured about the component's center
            of mass. 0 if this is a point mass.
        Ixy : Vectorizable
            Respective component of the inertia tensor, as measured about the component's center
            of mass. 0 if the component is symmetric about the x-z plane (its left and right sides
            alike, as most airplanes) or about the y-z plane.
        Iyz : Vectorizable
            Respective component of the inertia tensor, as measured about the component's center
            of mass. 0 if the component is symmetric about the x-z plane (its left and right sides
            alike) or about the x-y plane.
        Ixz : Vectorizable
            Respective component of the inertia tensor, as measured about the component's center
            of mass. 0 if the component is symmetric about the x-y plane or about the y-z plane.
            Left-right symmetry does not make it 0: an airplane's is not, unless its parts high and
            low balance fore and aft.
        """
        if mass is None and all(type(x) is float and x == 0 for x in (x_cg, y_cg, z_cg, Ixx, Iyy, Izz, Ixy, Iyz, Ixz)):
            mass = 0  # Nothing at all, as in `sum(parts, start=asb.MassProperties())`: no mistake to warn of
        if mass is None:
            import warnings

            warnings.warn(
                "Defining a MassProperties object with zero mass. This can cause problems (divide-by-zero) in dynamics calculations, if this is not intended.\nTo silence this warning, please explicitly set `mass=0` in the MassProperties constructor.",
                stacklevel=_user_stacklevel(),
            )
            mass = 0

        self.mass = mass
        self.x_cg = x_cg
        self.y_cg = y_cg
        self.z_cg = z_cg
        self.Ixx = Ixx
        self.Iyy = Iyy
        self.Izz = Izz
        self.Ixy = Ixy
        self.Iyz = Iyz
        self.Ixz = Ixz

    def __repr__(self) -> str:
        def fmt(x: float | Any, width=14) -> str:
            if isinstance(x, (float, int)):
                if x == 0:
                    x = "0"
                else:
                    return f"{x:.8g}".rjust(width)
            return trim_string(str(x).rjust(width), length=40)

        return "\n".join(
            [
                "MassProperties instance:",
                f"                 Mass : {fmt(self.mass)}",
                f"    Center of Gravity : ({fmt(self.x_cg)}, {fmt(self.y_cg)}, {fmt(self.z_cg)})",
                "       Inertia Tensor : ",
                f"            (about CG)  [{fmt(self.Ixx)}, {fmt(self.Ixy)}, {fmt(self.Ixz)}]",
                f"                        [{fmt(self.Ixy)}, {fmt(self.Iyy)}, {fmt(self.Iyz)}]",
                f"                        [{fmt(self.Ixz)}, {fmt(self.Iyz)}, {fmt(self.Izz)}]",
            ]
        )

    def __getitem__(self, index) -> "MassProperties":
        """
        Index one item from each attribute of a MassProperties instance.

        Returns a new MassProperties instance.

        Parameters
        ----------
        index
            The index that is being called; e.g.,:

            >>> mass_props = MassProperties(mass=np.linspace(1, 2, 11))
            >>> first_mass_props = mass_props[0]

        Returns
        -------
        MassProperties
            A new MassProperties instance, where each attribute is subscripted at the given
            value, if possible.
        """
        self_length = len(self)

        # Python stops iterating over an object at the first IndexError
        if np.ndim(index) == 0 and not isinstance(index, slice):
            if not -self_length <= index < self_length:
                raise IndexError(
                    f"Index {index} is out of range for a MassProperties object of length {self_length}."
                )

        def get_item_of_attribute(a):
            if hasattr(a, "__len__") and hasattr(a, "__getitem__"):
                if len(a) == 1:
                    return a[0]
                elif len(a) == self_length:
                    return a[index]
                else:
                    try:
                        return a[index]
                    except IndexError:
                        raise IndexError(
                            f"A state variable could not be indexed; it has length {len(a)} while the "
                            f"parent has length {self_length}."
                        )
            else:
                return a

        inputs = {
            "mass": self.mass,
            "x_cg": self.x_cg,
            "y_cg": self.y_cg,
            "z_cg": self.z_cg,
            "Ixx": self.Ixx,
            "Iyy": self.Iyy,
            "Izz": self.Izz,
            "Ixy": self.Ixy,
            "Iyz": self.Iyz,
            "Ixz": self.Ixz,
        }

        return self.__class__(
            **{k: get_item_of_attribute(v) for k, v in inputs.items()}
        )

    def __iter__(self) -> Iterator["MassProperties"]:
        """Each of the items, as `self[i]` gives them."""
        return (self[i] for i in range(len(self)))

    def __len__(self) -> int:
        length = 1
        for v in [
            self.mass,
            self.x_cg,
            self.y_cg,
            self.z_cg,
            self.Ixx,
            self.Iyy,
            self.Izz,
            self.Ixy,
            self.Iyz,
            self.Ixz,
        ]:
            lv = np.length(v)
            if lv != 1:
                if length == 1:
                    length = lv
                elif length == lv:
                    pass
                else:
                    raise ValueError(
                        "State variables appear vectorized, but with different lengths!"
                    )
        return length

    def __array__(self, dtype=None, copy=None):
        """
        Allow NumPy array creation without infinite recursion in __len__ and __getitem__.

        The `dtype` and `copy` arguments follow the NumPy 2.0 `__array__` protocol. A
        newly-created (object-dtype, by default) array is always returned, so `copy=False`
        raises a ValueError.
        """
        if copy is False:
            raise ValueError(
                "Unable to avoid copy: converting a MassProperties object to a NumPy array always creates a new array."
            )
        return np.fromiter([self], dtype="O" if dtype is None else dtype).reshape(())

    def __neg__(self) -> "MassProperties":
        return -1 * self

    def __add__(self, other: "MassProperties") -> "MassProperties":
        """
        Combine one MassProperties object with another.
        """
        if not isinstance(other, MassProperties):
            raise TypeError(
                "MassProperties objects can only be added to other MassProperties objects."
            )

        total_mass = self.mass + other.mass
        if isinstance(total_mass, (float, int)) and total_mass != 0:  # A number, also of NumPy: as fast as can be
            total_x_cg = (self.mass * self.x_cg + other.mass * other.x_cg) / total_mass
            total_y_cg = (self.mass * self.y_cg + other.mass * other.y_cg) / total_mass
            total_z_cg = (self.mass * self.z_cg + other.mass * other.z_cg) / total_mass
        else:  # Where the total mass is zero, such as of two empty tanks of a batch, each counts as half a unit of mass:
            # the center of gravity is the mean of the two, the limit where both masses vanish alike, with finite
            # derivatives. Elsewhere, `half` is 0, and the numbers are the same to the bit.
            divisor = total_mass + (total_mass == 0)  # (Operators, which cost less than functions for tensors)
            half = (divisor - total_mass) / 2
            mass_a, mass_b = self.mass + half, other.mass + half
            total_x_cg = (mass_a * self.x_cg + mass_b * other.x_cg) / divisor
            total_y_cg = (mass_a * self.y_cg + mass_b * other.y_cg) / divisor
            total_z_cg = (mass_a * self.z_cg + mass_b * other.z_cg) / divisor
        self_inertia_tensor_elements = self.get_inertia_tensor_about_point(
            x=total_x_cg, y=total_y_cg, z=total_z_cg, return_tensor=False
        )
        other_inertia_tensor_elements = other.get_inertia_tensor_about_point(
            x=total_x_cg, y=total_y_cg, z=total_z_cg, return_tensor=False
        )

        total_inertia_tensor_elements = [
            I__ + J__
            for I__, J__ in zip(
                self_inertia_tensor_elements, other_inertia_tensor_elements
            )
        ]

        return MassProperties(
            mass=total_mass,
            x_cg=total_x_cg,
            y_cg=total_y_cg,
            z_cg=total_z_cg,
            Ixx=total_inertia_tensor_elements[0],
            Iyy=total_inertia_tensor_elements[1],
            Izz=total_inertia_tensor_elements[2],
            Ixy=total_inertia_tensor_elements[3],
            Iyz=total_inertia_tensor_elements[4],
            Ixz=total_inertia_tensor_elements[5],
        )

    def __radd__(self, other: "MassProperties | int") -> "MassProperties":
        """
        Allow sum() to work with MassProperties objects, which starts from 0.

        Basically, makes addition commutative.
        """
        if isinstance(other, MassProperties):
            return self.__add__(other)
        if other == 0:
            return self
        raise TypeError(
            "MassProperties objects can only be added to other MassProperties objects."
        )

    def __sub__(self, other: "MassProperties") -> "MassProperties":
        """
        Subtract one MassProperties object from another. (Opposite of `__add__()`.)
        """
        return self.__add__(-other)

    def __mul__(self, other: float) -> "MassProperties":
        """
        Multiply the mass properties by a scalar.

        Returns a new MassProperties object that is equivalent to if you had summed together N
        (with `other` interpreted as N) identical MassProperties objects.
        """
        return MassProperties(
            mass=self.mass * other,
            x_cg=self.x_cg,
            y_cg=self.y_cg,
            z_cg=self.z_cg,
            Ixx=self.Ixx * other,
            Iyy=self.Iyy * other,
            Izz=self.Izz * other,
            Ixy=self.Ixy * other,
            Iyz=self.Iyz * other,
            Ixz=self.Ixz * other,
        ).copy()  # So that it shares no center of gravity with this one

    def __rmul__(self, other: float) -> "MassProperties":
        """
        Allow multiplication of a scalar by a MassProperties object.

        Makes multiplication commutative.
        """
        return self.__mul__(other)

    def __truediv__(self, other: float) -> "MassProperties":
        """
        Divide the mass properties by a scalar.

        Returns a new MassProperties object that is equivalent to if you had divided the mass of
        the current MassProperties object by a factor.
        """
        return self.__mul__(1 / other)

    def allclose(
        self, other: "MassProperties", rtol=1e-5, atol=1e-8, equal_nan=False
    ) -> bool:
        """
        Check whether all mass properties of this object are close to those of another.

        Parameters
        ----------
        other : MassProperties
            The other MassProperties object to compare against.
        rtol : float
            Relative tolerance; passed to `np.allclose()`.
        atol : float
            Absolute tolerance; passed to `np.allclose()`.
        equal_nan : bool
            Whether to compare NaN values as equal; passed to `np.allclose()`.

        Returns
        -------
        bool
            True if all mass properties are close, False otherwise.
        """
        return all(
            [
                np.allclose(
                    getattr(self, attribute),
                    getattr(other, attribute),
                    rtol=rtol,
                    atol=atol,
                    equal_nan=equal_nan,
                )
                for attribute in [
                    "mass",
                    "x_cg",
                    "y_cg",
                    "z_cg",
                    "Ixx",
                    "Iyy",
                    "Izz",
                    "Ixy",
                    "Iyz",
                    "Ixz",
                ]
            ]
        )

    @property
    def xyz_cg(self):
        """Return the location of the center of gravity as an (x_cg, y_cg, z_cg) tuple."""
        return self.x_cg, self.y_cg, self.z_cg

    @property
    def inertia_tensor(self):
        """
        Return the inertia tensor about the component's centroid, as an array of shape (3, 3).

        For a batch, such as a mass for each operating point, its shape is (..., 3, 3): the axes of the batch come first.
        """
        return _matrix(
            [
                [self.Ixx, self.Ixy, self.Ixz],
                [self.Ixy, self.Iyy, self.Iyz],
                [self.Ixz, self.Iyz, self.Izz],
            ]
        )

    def inv_inertia_tensor(self):
        """
        Compute the inverse of the inertia tensor.

        This is done in a slightly more efficient way than raw inversion, by exploiting the
        tensor's known structure.

        If you are effectively using this inertia tensor to solve a linear system, you should use
        a linear algebra solve() method (ideally via Cholesky decomposition) instead, for best
        speed.

        Its shape is that of `inertia_tensor`: (3, 3), or (..., 3, 3) for a batch.
        """
        iIxx, iIyy, iIzz, iIxy, iIyz, iIxz = np.linalg.inv_symmetric_3x3(
            m11=self.Ixx,
            m22=self.Iyy,
            m33=self.Izz,
            m12=self.Ixy,
            m23=self.Iyz,
            m13=self.Ixz,
        )
        return _matrix([[iIxx, iIxy, iIxz], [iIxy, iIyy, iIyz], [iIxz, iIyz, iIzz]])

    def get_inertia_tensor_about_point(
        self,
        x: Vectorizable = 0.0,
        y: Vectorizable = 0.0,
        z: Vectorizable = 0.0,
        return_tensor: bool = True,
    ):
        """
        Return the inertia tensor about an arbitrary point.

        Uses the parallel axis theorem (tensor generalization):
        https://en.wikipedia.org/wiki/Parallel_axis_theorem#Tensor_generalization

        Parameters
        ----------
        x : Vectorizable
            x-position of the new point, in the same axes as this MassProperties instance is
            specified in.
        y : Vectorizable
            y-position of the new point, in the same axes as this MassProperties instance is
            specified in.
        z : Vectorizable
            z-position of the new point, in the same axes as this MassProperties instance is
            specified in.
        return_tensor : bool
            A switch for the desired return type; see below for details.

        Returns
        -------
        ndarray or tuple
            If `return_tensor` is True, the new inertia tensor, as an array of shape (3, 3), or
            (..., 3, 3) for a batch, whose axes come first.

            If `return_tensor` is False, the components of the new inertia tensor, as a tuple.
            If J is the new inertia tensor, the tuple returned is
            (Jxx, Jyy, Jzz, Jxy, Jyz, Jxz).
        """

        R = [x - self.x_cg, y - self.y_cg, z - self.z_cg]
        RdotR = np.dot(R, R, manual=True)

        Jxx = self.Ixx + self.mass * (RdotR - R[0] ** 2)
        Jyy = self.Iyy + self.mass * (RdotR - R[1] ** 2)
        Jzz = self.Izz + self.mass * (RdotR - R[2] ** 2)
        Jxy = self.Ixy - self.mass * R[0] * R[1]
        Jyz = self.Iyz - self.mass * R[1] * R[2]
        Jxz = self.Ixz - self.mass * R[2] * R[0]

        if return_tensor:
            return _matrix(
                [
                    [Jxx, Jxy, Jxz],
                    [Jxy, Jyy, Jyz],
                    [Jxz, Jyz, Jzz],
                ]
            )
        else:
            return Jxx, Jyy, Jzz, Jxy, Jyz, Jxz

    def is_physically_possible(self) -> bool:
        """
        Check whether this MassProperties object can correspond to a real physical object.

        Assumes that all physically-possible objects have a positive mass (or density).

        Some special edge cases:

        - A MassProperties object with mass of 0 (i.e., null object) will return True. Note: this
          will return True even if the inertia tensor is not zero (which would basically be
          infinitesimal point masses at infinite distance).

        - A MassProperties object that is a point mass (i.e., inertia tensor is all zeros) will
          return True.

        Returns
        -------
        bool
            True if the MassProperties object is physically possible, False otherwise. For a batch, whether all of
            its objects are.
        """

        ### This checks the basics
        # For rods, plates, and point masses, some of these conditions are exact equalities, so allow
        # for round-off.
        tolerance = 1e-9 * (np.abs(self.Ixx) + np.abs(self.Iyy) + np.abs(self.Izz))

        impossible_conditions = [
            self.mass < 0,
            self.Ixx < -tolerance,
            self.Iyy < -tolerance,
            self.Izz < -tolerance,
        ]

        eigs = np.linalg.eigvalsh(self.inertia_tensor)  # Real, as the tensor is symmetric

        # ## This checks that the inertia tensor is positive definite, which is a necessary but not sufficient
        # condition for an inertia tensor to be physically possible.
        impossible_conditions.extend(
            [
                eigs[..., 0] < -tolerance,
                eigs[..., 1] < -tolerance,
                eigs[..., 2] < -tolerance,
            ]
        )

        # ## This checks the triangle inequality, which is a necessary but not sufficient condition for an inertia
        # tensor to be physically possible.
        impossible_conditions.extend(
            [
                eigs[..., 0] + eigs[..., 1] < eigs[..., 2] - tolerance,
                eigs[..., 0] + eigs[..., 2] < eigs[..., 1] - tolerance,
                eigs[..., 1] + eigs[..., 2] < eigs[..., 0] - tolerance,
            ]
        )

        return not any(np.any(condition) for condition in impossible_conditions)

    def _check_that_it_has_inertia(self) -> None:
        """
        Raise an error if a moment of inertia is zero, so that a moment would give infinite rates.
        """
        for name in ("Ixx", "Iyy", "Izz"):
            inertia = getattr(self, name)
            if not np.is_symbolic(inertia) and np.any(inertia == 0):
                raise ValueError(
                    f"`{name}` of the `mass_props` is zero, but the rotation of a rigid body depends on it. Give "
                    "`Ixx`, `Iyy` and `Izz` to `asb.MassProperties`, or estimate them with "
                    "`asb.mass_properties_from_radius_of_gyration()`."
                )

    def is_point_mass(self) -> bool:
        """
        Return True if this MassProperties object corresponds to a point mass, False otherwise.
        """
        return np.allclose(self.inertia_tensor, 0)

    def generate_possible_set_of_point_masses(
        self,
        method: str = "optimization",
        check_if_already_a_point_mass: bool = True,
    ) -> list["MassProperties"]:
        """
        Generate a set of point masses that, when combined, would yield this MassProperties object.

        The point masses are represented as MassProperties objects with zero inertia tensors.

        Note that there are an infinite number of possible sets of point masses that could yield
        this MassProperties object. This method returns one possible set of point masses, but
        there are many others.

        Parameters
        ----------
        method : str
            Has no effect; retained for backwards compatibility only. (The point masses used to be
            found by optimization, which sometimes failed.)
        check_if_already_a_point_mass : bool
            If True, first check whether this object is already a point mass; if it is, return it
            directly (as a single-element list) instead of generating a new set of point masses.

        Returns
        -------
        list[MassProperties]
            A list of MassProperties objects, each of which is a point mass (i.e., zero inertia
            tensor). These are four equal masses at the vertices of a tetrahedron, stretched to
            give the right inertia tensor.

        Examples
        --------
        >>> mp = MassProperties(mass=1, Ixx=1, Iyy=1, Izz=1, Ixy=0.1, Iyz=-0.1, Ixz=0.1)
        >>> point_masses = mp.generate_possible_set_of_point_masses()
        >>> mp.allclose(sum(point_masses))  # Asserts these are equal, within tolerance
        True
        """
        if check_if_already_a_point_mass:
            if self.is_point_mass():
                return [self]

        if not (self.mass > 0 and self.is_physically_possible()):
            raise ValueError(
                "No set of point masses can have these mass properties, since they are not physically possible:\n"
                f"{self}"
            )

        # The inertia tensor I follows from the second moments of mass S = sum(m * r * r^T), where r
        # is relative to the center of mass, as I = trace(S) * identity - S. Solve this for S:
        inertia_tensor = np.array(self.inertia_tensor, dtype=float)
        second_moments = np.trace(inertia_tensor) / 2 * np.eye(3) - inertia_tensor

        # The vertices of a tetrahedron, as columns t. Since sum(t) = 0 and sum(t * t^T) = 4 * identity,
        # masses of mass/4 at r = A @ t have S = mass * A @ A^T, for any matrix A.
        tetrahedron = np.array([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])
        eigenvalues, eigenvectors = np.linalg.eigh(second_moments)
        A = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0) / self.mass)

        return [
            MassProperties(
                mass=self.mass / 4,
                x_cg=self.x_cg + dx,
                y_cg=self.y_cg + dy,
                z_cg=self.z_cg + dz,
            )
            for dx, dy, dz in (A @ tetrahedron).T
        ]

    @classmethod
    def from_AVL(cls, path: Path | str) -> "MassProperties":
        """
        Read the mass properties from an AVL mass file (`.mass`), and add up all of its items.

        The units of the file (`Lunit`, `Munit`) are converted to meters and kilograms. Gravity and
        density are not read, as these belong in the analysis.

        Examples
        --------
        >>> airplane = asb.Airplane.from_AVL("my_airplane.avl")
        >>> mass_props = asb.MassProperties.from_AVL("my_airplane.mass")

        Parameters
        ----------
        path : Path | str
            The path of the `.mass` file.

        Returns
        -------
        MassProperties
            The mass properties of the airplane, in geometry axes.
        """
        from aerosandbox.geometry.airplane_readers import read_AVL_mass

        return read_AVL_mass(path)

    @classmethod
    def from_XFLR5(
        cls, path: Path | str, airfoils: "Mapping[str, Airfoil] | None" = None
    ) -> "MassProperties":
        """
        Read the mass properties from an XFLR5 plane file (`.xml`): its point masses, and the masses of
        its wings and body, which XFLR5 spreads over the volume of the wing and the skin of the body.

        Parameters
        ----------
        path : Path | str
            The path of the `.xml` file.
        airfoils : Mapping[str, Airfoil] | None
            The airfoils, by their names in XFLR5; see `asb.Airplane.from_XFLR5()`.

        Returns
        -------
        MassProperties
            The mass properties of the airplane, in geometry axes.
        """
        from aerosandbox.geometry.airplane_readers import read_XFLR5

        mass_properties = read_XFLR5(path, airfoils, warn=False)[1]
        if mass_properties is None:
            raise ValueError(f"{path}: this file has no masses.")
        return mass_properties

    def export_AVL_mass_file(
        self,
        filename,
    ) -> None:
        """
        Export this MassProperties object to an AVL mass file.

        Note: AVL uses the SolidWorks convention for inertia tensors, which is different from the
        typical mathematical convention, and the convention used by this MassProperties class. In
        short, these differ by a sign flip in the products of inertia. More details available in
        the MassProperties docstring. See also:
        https://en.wikipedia.org/wiki/Moment_of_inertia#Inertia_tensor

        Parameters
        ----------
        filename
            The filename to export to.

        Returns
        -------
        None
        """
        lines = [
            "Lunit = 1.0 m",
            "Munit = 1.0 kg",
            "Tunit = 1.0 s",
            "",
            "g     = 9.81",
            "rho   = 1.225",
            "",
        ]

        # AVL ignores what comes after the 128th character of a line. These numbers have at most 12
        # characters (11 if positive), so they fit if they are not padded.
        def fmt(x: float) -> str:
            return f"{x:.6g}"

        lines.extend(
            [
                "#  mass x_cg y_cg z_cg Ixx Iyy Izz Ixy Ixz Iyz",
                " ".join(
                    [
                        fmt(x)
                        for x in [
                            self.mass,
                            self.x_cg,
                            self.y_cg,
                            self.z_cg,
                            self.Ixx,
                            self.Iyy,
                            self.Izz,
                            -self.Ixy,
                            -self.Ixz,
                            -self.Iyz,
                        ]
                    ]
                ),
            ]
        )

        with open(_to_write(filename), "w+") as f:
            f.write("\n".join(lines))


if __name__ == "__main__":
    mp1 = MassProperties(mass=1)
    mp2 = MassProperties(mass=1, x_cg=1)
    mps = mp1 + mp2
    assert mps.x_cg == 0.5

    assert mp1 + mp2 - mp2 == mp1

    def r():
        return np.random.randn()

    valid = False
    while not valid:
        mass_props = MassProperties(
            mass=r(),
            x_cg=r(),
            y_cg=r(),
            z_cg=r(),
            Ixx=r(),
            Iyy=r(),
            Izz=r(),
            Ixy=r(),
            Iyz=r(),
            Ixz=r(),
        )
        valid = mass_props.is_physically_possible()  # adds a bunch of checks
