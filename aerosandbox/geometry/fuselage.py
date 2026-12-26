from aerosandbox.common import _unexpected_arguments_error
from aerosandbox import AeroSandboxObject
from typing import Any, Callable, Literal, Sequence
import aerosandbox.numpy as np
import copy
from aerosandbox.numpy.typing import Scalar, Vectorizable
from aerosandbox.weights.mass_properties import MassProperties
from aerosandbox.weights.mass_properties_of_shapes import _mass_properties_of_loft


class Fuselage(AeroSandboxObject):
    """
    A fuselage or another slender body (pod, fuel tank, etc.), given by its cross-sections.

    A fuselage consists chiefly of a collection of cross-sections, or "xsecs". A
    cross-section is a 2D "slice" of a fuselage. These can be accessed with
    `Fuselage.xsecs`, which gives a list of xsecs in the Fuselage. Each xsec is a
    FuselageXSec object, a class that is defined separately.

    You may also see references to fuselage "sections", which are different from
    cross-sections (xsecs)! Sections are the portions of the fuselage that are in between
    xsecs. In other words, a fuselage with N cross-sections (xsecs, FuselageXSec objects)
    will always have N-1 sections. Sections are never explicitly defined, since you can get
    all needed information by lofting from the adjacent cross-sections. For example,
    section 0 (the first one) is a loft between cross-sections 0 and 1.

    Fuselages are lofted linearly between cross-sections.
    """

    def __init__(
        self,
        name: str | None = "Untitled",
        xsecs: Sequence["FuselageXSec"] | None = None,
        color: (str | tuple[float]) | None = None,
        analysis_specific_options: dict[type, dict[str, Any]] | None = None,
        **kwargs,  # Only to allow for capturing of deprecated arguments, don't use this.
    ):
        """
        Define a new fuselage object.

        Parameters
        ----------
        name : str | None
            Name of the fuselage [optional]. It can help when debugging to give each fuselage a
            sensible name.
        xsecs : Sequence["FuselageXSec"] | None
            A list of fuselage cross-sections ("xsecs") in the form of FuselageXSec objects.
        color : (str | tuple[float]) | None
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
        analysis_specific_options : dict[type, dict[str, Any]] | None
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

            This is more easily demonstrated / understood with an example:

            >>> analysis_specific_options = {
            >>>     asb.AeroBuildup: dict(
            >>>         nose_fineness_ratio=4,
            >>>     )
            >>> }
        """
        ### Set defaults
        if xsecs is None:
            xsecs: list["FuselageXSec"] = []
        if analysis_specific_options is None:
            analysis_specific_options = {}

        ### Initialize
        self.name = name
        self.xsecs = xsecs
        self.color = color
        self.analysis_specific_options = analysis_specific_options

        ### Handle deprecated parameters
        if "symmetric" in kwargs:
            raise DeprecationWarning(
                "The `symmetric` argument for Fuselage objects is deprecated. Make your fuselages separate instead!"
            )

        if "xyz_le" in kwargs:
            import warnings

            warnings.warn(
                "The `xyz_le` input for Fuselage is pending deprecation and will be removed in a future version. Use Fuselage().translate(xyz) instead.",
                stacklevel=2,
            )
            xyz_le = kwargs.pop("xyz_le")
            self.xsecs = [xsec.translate(xyz_le) for xsec in self.xsecs]

        if kwargs:
            raise _unexpected_arguments_error(Fuselage, kwargs)

    def __repr__(self) -> str:
        n_xsecs = len(self.xsecs)
        return f"Fuselage '{self.name}' ({len(self.xsecs)} {'xsec' if n_xsecs == 1 else 'xsecs'})"

    def add_loft(
        self,
        kind: Literal["linear", "ellipsoid-nose"],
        to_xsec: "FuselageXSec",
        from_xsec: "FuselageXSec | None" = None,
        n_points: int = 5,
        spacing: Callable[[float, float, int], np.ndarray] = np.cosspace,
    ) -> "Fuselage":
        raise NotImplementedError  # Function under construction!
        ### Set defaults
        if from_xsec is None:
            if len(self.xsecs) == 0:
                from_xsec = FuselageXSec(xyz_c=[0, 0, 0], width=0, height=0, shape=2)
            else:
                from_xsec = self.xsecs[-1]

        ### Define a nondimensional coordinate
        t = spacing(0, 1, n_points)

        if kind == "linear":
            new_xsecs = [
                FuselageXSec(
                    xyz_c=from_xsec.xyz_c * (1 - ti) + to_xsec.xyz_c * ti,
                    width=from_xsec.width * (1 - ti) + to_xsec.width * ti,
                    height=from_xsec.height * (1 - ti) + to_xsec.height * ti,
                    shape=from_xsec.shape * (1 - ti) + to_xsec.shape * ti,
                    analysis_specific_options=from_xsec.analysis_specific_options,
                )
                for ti in t
            ]
        elif kind == "ellipsoid-nose":
            new_xsecs = [
                FuselageXSec(
                    xyz_c=from_xsec.xyz_c * (1 - ti) + to_xsec.xyz_c * ti,
                    width=from_xsec.width * (1 - ti) + to_xsec.width * ti,
                    height=from_xsec.height * (1 - ti) + to_xsec.height * ti,
                    shape=from_xsec.shape * (1 - ti) + to_xsec.shape * ti,
                    analysis_specific_options=from_xsec.analysis_specific_options,
                )
                for ti in t
            ]

        self.xsecs.extend(new_xsecs)

    def translate(self, xyz: np.ndarray | Sequence[float]) -> "Fuselage":
        """
        Translate the entire Fuselage by a certain amount.

        Parameters
        ----------
        xyz : np.ndarray | Sequence[float]
            The amount to translate the Fuselage. Given as a 3-element vector.

        Returns
        -------
        Fuselage
            The new Fuselage object.
        """
        new_fuse = copy.copy(self)
        new_fuse.xsecs = [xsec.translate(xyz) for xsec in new_fuse.xsecs]
        return new_fuse

    def area_wetted(self) -> float:
        """
        Return the wetted area of the fuselage.

        This is the area of the skin between the cross-sections. It includes a flat nose or tail
        only if that is modeled, with a cross-section of zero size at the same place.

        Returns
        -------
        float
            The wetted area of the fuselage.
        """
        area = 0

        for xsec_a, xsec_b in zip(self.xsecs[:-1], self.xsecs[1:]):
            perimeter_a = xsec_a.xsec_perimeter()
            perimeter_b = xsec_b.xsec_perimeter()

            # The vector between the centers, and its component normal to the xsecs
            separation = xsec_b.xyz_c - xsec_a.xyz_c
            normal = xsec_a.compute_frame()[0] + xsec_b.compute_frame()[0]
            separation_squared = np.dot(separation, separation)
            normal_separation_squared = np.dot(separation, normal) ** 2 / (
                np.dot(normal, normal) + 1e-16
            )

            # The distance that the skin moves inward from one xsec to the other. For a circle, this
            # radius is the radius. For any shape, it gives a flat end its exact area.
            radius_change = 2 * (
                xsec_a.xsec_area() / (perimeter_a + 1e-16)
                - xsec_b.xsec_area() / (perimeter_b + 1e-16)
            )

            # The length of the skin, as a root-mean-square around the perimeter. (A tangential offset
            # of the centers adds half of its square, the mean of cos^2.)
            slant_length = (
                (normal_separation_squared + separation_squared) / 2
                + radius_change**2
                + 1e-100
            ) ** 0.5

            area += (perimeter_a + perimeter_b) / 2 * slant_length

        return area

    def area_projected(
        self,
        type: Literal["XY", "XZ"] = "XY",
    ) -> float:
        """
        Return the area of the fuselage as projected onto one of the principal planes.

        The cross-sections must run from one end to the other. If they fold back, as in a nacelle that
        is drawn with its inner duct, the inner part counts twice.

        Parameters
        ----------
        type : Literal["XY", "XZ"]
            A string, which determines which principal plane to use for projection. One of:

            * "XY", in which case the projected area is onto the XY plane (i.e., top-down)

            * "XZ", in which case the projected area is onto the XZ plane (i.e., side-view)

        Returns
        -------
        float
            The projected area.
        """
        return self._projected_area_and_x_moment(type)[0]

    def _projected_area_and_x_moment(
        self, type: Literal["XY", "XZ"]
    ) -> tuple[float, float]:
        """
        Compute the area projected onto a principal plane, and its first moment about x = 0.

        The area is that of the side plus that of the end that faces the plane. This is exact for
        straight cylinders of elliptical cross-section, in any direction. For other shapes, the end is
        the largest projection of any cross-section.

        Parameters
        ----------
        type : Literal["XY", "XZ"]
            The plane to project onto; see `area_projected()`.

        Returns
        -------
        tuple[float, float]
            A tuple of (area, x_moment).
        """
        if type == "XY":
            normal = 2
        elif type == "XZ":
            normal = 1
        else:
            raise ValueError("Bad value of `type`!")

        frames = self._compute_frames()

        def triangle_area(xsec, frame, step):
            """Half of the parallelogram of a step along the fuselage and the visible width there."""
            width = xsec.width * np.cross(step, frame[1])[normal]
            height = xsec.height * np.cross(step, frame[2])[normal]
            return (width**2 + height**2 + 1e-100) ** 0.5 / 2

        side_area = 0
        side_x_moment = 0
        for i in range(len(self.xsecs) - 1):
            step = self.xsecs[i + 1].xyz_c - self.xsecs[i].xyz_c
            triangle_a, triangle_b = [
                triangle_area(self.xsecs[k], frames[k], step) for k in (i, i + 1)
            ]
            area = triangle_a + triangle_b
            side_area += area
            side_x_moment += (
                self.xsecs[i].xyz_c[0] * area
                + step[0] * (triangle_a + 2 * triangle_b) / 3
            )

        ends = [
            np.fabs(xsec.xsec_area() * frame[0][normal])
            for xsec, frame in zip(self.xsecs, frames)
        ]
        end_area = 0
        for end in ends:
            end_area = np.maximum(end_area, end)
        end_x = sum(end * xsec.xyz_c[0] for end, xsec in zip(ends, self.xsecs)) / (
            sum(ends) + 1e-100
        )

        return side_area + end_area, side_x_moment + end_area * end_x

    def area_base(self) -> float:
        """
        Return the area of the base (i.e. "trailing edge") of the fuselage.

        Useful for certain types of drag calculation.

        Returns
        -------
        float
            The area of the base of the fuselage.
        """
        return self.xsecs[-1].xsec_area()

    def fineness_ratio(
        self,
        assumed_shape: Literal["cylinder", "sears-haack"] = "cylinder",
    ) -> float:
        """
        Approximate the fineness ratio using the volume and length.

        The fineness ratio of a fuselage is defined as:

            FR = length / max_diameter

        Parameters
        ----------
        assumed_shape : Literal["cylinder", "sears-haack"]
            A string, which determines the assumed shape of the fuselage for the
            approximation. One of:

            * "cylinder", in which case the fuselage is assumed to have a cylindrical shape.

            * "sears-haack", in which case the fuselage is assumed to have Sears-Haack
              fuselage shape.

        Returns
        -------
        float
            An approximate value of the fuselage's fineness ratio.
        """
        if assumed_shape == "cylinder":
            return np.sqrt(self.length() ** 3 / self.volume() * np.pi / 4)
        elif assumed_shape in ("sears-haack", "sears_haack"):
            length = self.length()

            r_max = np.sqrt(self.volume() / length / (3 * np.pi**2 / 16))
            return length / (2 * r_max)
        else:
            raise ValueError(f"Invalid assumed_shape {assumed_shape!r}")

    def length(self) -> float:
        """
        Return the total front-to-back length of the fuselage.

        Measured as the distance between the centers of the leading and trailing cross-sections, in
        any direction.

        Returns
        -------
        float
            The total front-to-back length of the fuselage.
        """
        return np.linalg.norm(self.xsecs[-1].xyz_c - self.xsecs[0].xyz_c)

    def volume(self, _sectional: bool = False) -> float | list[float]:
        """
        Compute the volume of the Fuselage.

        Parameters
        ----------
        _sectional : bool
            A boolean. If False, returns the total volume. If True, returns a list of volumes
            for each of the `n-1` lofted sections (between the `n` fuselage cross-sections in
            fuselage.xsec).

        Returns
        -------
        float | list[float]
            The computed volume.
        """
        sectional_volumes = []
        frames = self._compute_frames()

        for i in range(len(self.xsecs) - 1):
            xsec_a, xsec_b = self.xsecs[i], self.xsecs[i + 1]
            (xg_a, yg_a, zg_a), (xg_b, yg_b, zg_b) = frames[i], frames[i + 1]

            # The width and height vectors of the xsecs vary linearly along the section, so the
            # area vector (their cross product, times a factor for the shape) is quadratic, and
            # this integral of it is exact if both xsecs have the same shape.
            area_vector_a = xsec_a.xsec_area() * xg_a
            area_vector_b = xsec_b.xsec_area() * xg_b
            mean_shape_factor = (
                xsec_a._area_shape_factor() + xsec_b._area_shape_factor()
            ) / 2
            cross_term = (
                mean_shape_factor
                * (
                    xsec_a.width * xsec_b.height * np.cross(yg_a, zg_b)
                    + xsec_b.width * xsec_a.height * np.cross(yg_b, zg_a)
                )
                / 2
            )
            sectional_volumes.append(
                np.dot(
                    xsec_b.xyz_c - xsec_a.xyz_c,
                    area_vector_a + area_vector_b + cross_term,
                )
                / 3
            )

        volume = sum(sectional_volumes)

        # The volume is positive in total, no matter whether the xsecs are given from nose to tail
        # or from tail to nose, and whether their normal vectors point forward or backward.
        sign = np.where(volume < 0, -1, 1)

        if _sectional:
            return [sign * v for v in sectional_volumes]
        else:
            return sign * volume

    def mass_properties(
        self,
        density: Scalar = 0.0,
        areal_density: Scalar = 0.0,
        linear_density: Scalar = 0.0,
    ) -> MassProperties:
        """
        Compute the mass, center of gravity, and inertia of the fuselage from its shape.

        The mass is the sum of up to three parts, each with a uniform density: a solid inside, a
        skin, and a line through the centers of the cross-sections (e.g., a boom or wiring). The
        shape has straight lines between the cross-sections.

        For typical densities, see `material_densities` and `material_areal_densities` in
        `aerosandbox.library.mass_structural`.

        Parameters
        ----------
        density : Scalar
            Mass per volume of the inside [kg/m^3], e.g., of solid foam.
        areal_density : Scalar
            Mass per area of the skin [kg/m^2]. As in `area_wetted()`, this includes a flat nose or
            tail only if that is modeled, with a cross-section of zero size at the same place.
        linear_density : Scalar
            Mass per length along the center line [kg/m].

        Returns
        -------
        MassProperties
            The mass properties, in geometry axes. To add other parts, use `+`.

        Examples
        --------
        >>> fuselage = asb.Fuselage(
        >>>     xsecs=[
        >>>         asb.FuselageXSec(xyz_c=[0, 0, 0], radius=0),
        >>>         asb.FuselageXSec(xyz_c=[0.2, 0, 0], width=0.1, height=0.14, shape=3),
        >>>         asb.FuselageXSec(xyz_c=[1, 0, 0.05], radius=0.02),
        >>>     ],
        >>> )
        >>> shell = fuselage.mass_properties(areal_density=0.4)
        >>> battery = asb.MassProperties(mass=0.3, x_cg=0.15)
        >>> shell + battery
        """
        # The small offset keeps the derivative with respect to the `shape` finite.
        theta = np.linspace(0, 2 * np.pi, 361)[:-1] + 1e-9
        return _mass_properties_of_loft(
            outlines=self._get_outlines(theta),
            center_line=[xsec.xyz_c for xsec in self.xsecs],
            density=density,
            areal_density=areal_density,
            linear_density=linear_density,
            name=f"Fuselage '{self.name}'",
        )

    def x_centroid_projected(
        self,
        type: Literal["XY", "XZ"] = "XY",
    ) -> float:
        """
        Return the x_g coordinate of the centroid of the planform area.

        Parameters
        ----------
        type : Literal["XY", "XZ"]
            A string, which determines which principal plane to use for projection. One of:

            * "XY", in which case the projected area is onto the XY plane (i.e., top-down)

            * "XZ", in which case the projected area is onto the XZ plane (i.e., side-view)

        Returns
        -------
        float
            The x_g coordinate of the centroid.
        """
        area, x_moment = self._projected_area_and_x_moment(type)
        return x_moment / area

    def mesh_body(
        self,
        method: Literal["quad", "tri"] = "quad",
        tangential_resolution: int = 36,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Mesh the fuselage as a solid (thickened) body.

        Uses the `(points, faces)` standard mesh format. For reference on this format, see the
        documentation in `aerosandbox.geometry.mesh_utilities`.

        Parameters
        ----------
        method : Literal["quad", "tri"]
            A string, which determines whether to mesh the fuselage as a series of
            quadrilaterals or triangles.

            * "quad" meshes the fuselage as a series of quadrilaterals.

            * "tri" meshes the fuselage as a series of triangles.
        tangential_resolution : int
            An integer, which determines the number of points to use to mesh each
            cross-section.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Standard unstructured mesh format: A tuple of `points` and `faces`, where:

            * `points` is a `n x 3` array of points, where `n` is the number of points in the
              mesh.

            * `faces` is a `m x 3` array of faces if `method` is "tri", or a `m x 4` array of
              faces if `method` is "quad".

                * Each row of `faces` is a list of indices into `points`, which specifies a
                  face.
        """

        t = np.linspace(0, 2 * np.pi, tangential_resolution + 1)[:-1]

        points = np.concatenate(self._get_outlines(t), axis=0)

        faces = []

        num_i = len(self.xsecs)
        num_j = len(t)

        def index_of(iloc, jloc):
            return iloc * num_j + (jloc % num_j)

        def add_face(*indices):
            entry = list(indices)
            if method == "quad":
                faces.append(entry)
            elif method == "tri":
                faces.append([entry[0], entry[1], entry[3]])
                faces.append([entry[1], entry[2], entry[3]])

        for i in range(num_i - 1):
            for j in range(num_j):
                add_face(
                    index_of(i, j),
                    index_of(i, j + 1),
                    index_of(i + 1, j + 1),
                    index_of(i + 1, j),
                )

        faces = np.array(faces)

        return points, faces

    def mesh_line(
        self,
        y_nondim: float | Sequence[float] = 0.0,
        z_nondim: float | Sequence[float] = 0.0,
    ) -> list[np.ndarray]:
        """
        Return points along a line that goes through each FuselageXSec object in this Fuselage.

        Parameters
        ----------
        y_nondim : float | Sequence[float]
            The nondimensional (width-normalized) y-coordinate that the line should go through.
            Can either be a single value used at all cross-sections, or can be an iterable of
            values to be used at the respective cross-sections.
        z_nondim : float | Sequence[float]
            The nondimensional (height-normalized) z-coordinate that the line should go
            through. Can either be a single value used at all cross-sections, or can be an
            iterable of values to be used at the respective cross-sections.

        Returns
        -------
        list[np.ndarray]
            A list of points, where each point is a 3-element array of the form `[x, y, z]`.
            Goes from the nose to the tail.
        """

        points_on_line: list[np.ndarray] = []

        try:
            if len(y_nondim) != len(self.xsecs):
                raise ValueError(
                    f"If `y_nondim` is an iterable, it should be the same length as `Fuselage.xsecs` ({len(self.xsecs)})."
                )
        except TypeError:
            pass

        try:
            if len(z_nondim) != len(self.xsecs):
                raise ValueError(
                    f"If `z_nondim` is an iterable, it should be the same length as `Fuselage.xsecs` ({len(self.xsecs)})."
                )
        except TypeError:
            pass

        for i, (xsec, frame) in enumerate(zip(self.xsecs, self._compute_frames())):
            origin = xsec.xyz_c
            _, yg_local, zg_local = frame

            try:
                xsec_y_nondim = y_nondim[i]
            except (TypeError, IndexError):
                xsec_y_nondim = y_nondim

            try:
                xsec_z_nondim = z_nondim[i]
            except (TypeError, IndexError):
                xsec_z_nondim = z_nondim

            xsec_point = origin + (
                xsec_y_nondim * (xsec.width / 2) * yg_local
                + xsec_z_nondim * (xsec.height / 2) * zg_local
            )
            points_on_line.append(xsec_point)

        return points_on_line

    def draw(self, *args, **kwargs):
        """
        Draw the fuselage; an alias for Airplane.draw().

        See the more general Airplane.draw() method for documentation.

        Parameters
        ----------
        *args
            Arguments to pass through to Airplane.draw().
        **kwargs
            Keyword arguments to pass through to Airplane.draw().

        Returns
        -------
        Any
            Same return as Airplane.draw().
        """
        from aerosandbox.geometry.airplane import Airplane

        return Airplane(fuselages=[self]).draw(*args, **kwargs)

    def draw_wireframe(self, *args, **kwargs):
        """
        Draw a wireframe of the fuselage; an alias for Airplane.draw_wireframe().

        See the more general Airplane.draw_wireframe() method for documentation.

        Parameters
        ----------
        *args
            Arguments to pass through to Airplane.draw_wireframe().
        **kwargs
            Keyword arguments to pass through to Airplane.draw_wireframe().

        Returns
        -------
        matplotlib.axes.Axes
            Same return as Airplane.draw_wireframe().
        """
        from aerosandbox.geometry.airplane import Airplane

        return Airplane(fuselages=[self]).draw_wireframe(*args, **kwargs)

    def draw_three_view(self, *args, **kwargs):
        """
        Draw a three-view of the fuselage; an alias for Airplane.draw_three_view().

        See the more general Airplane.draw_three_view() method for documentation.

        Parameters
        ----------
        *args
            Arguments to pass through to Airplane.draw_three_view().
        **kwargs
            Keyword arguments to pass through to Airplane.draw_three_view().

        Returns
        -------
        np.ndarray
            Same return as Airplane.draw_three_view().
        """
        from aerosandbox.geometry.airplane import Airplane

        return Airplane(fuselages=[self]).draw_three_view(*args, **kwargs)

    def subdivide_sections(
        self,
        ratio: int,
        spacing_function: Callable[[float, float, int], np.ndarray] = np.linspace,
    ) -> "Fuselage":
        """
        Generate a new Fuselage that subdivides the existing sections into smaller ones.

        Splits each section into N=`ratio` smaller subsections by inserting new cross-sections
        (xsecs) as needed.

        This can allow for finer aerodynamic resolution of sectional properties in certain
        analyses.

        Parameters
        ----------
        ratio : int
            The number of new sections to split each old section into.
        spacing_function : Callable[[float, float, int], np.ndarray]
            A function that takes in three arguments: the start, end, and number of points to
            generate.

            The default is `np.linspace`, which generates a linearly-spaced array of points.

            Other options include `np.cosspace`, which generates a cosine-spaced array of
            points.

        Returns
        -------
        Fuselage
            A new Fuselage object with subdivided sections.
        """
        if not (ratio >= 2 and isinstance(ratio, int)):
            raise ValueError("`ratio` must be an integer greater than or equal to 2.")

        new_xsecs = []
        length_fractions_along_section = spacing_function(0, 1, ratio + 1)[:-1]

        for xsec_a, xsec_b in zip(self.xsecs[:-1], self.xsecs[1:]):
            normal_a = xsec_a.compute_frame()[0]
            normal_b = xsec_b.compute_frame()[0]

            for s in length_fractions_along_section:
                if s == 0:
                    new_xsecs.append(copy.copy(xsec_a))
                    continue

                a_weight = 1 - s
                b_weight = s
                width = xsec_a.width * a_weight + xsec_b.width * b_weight
                height = xsec_a.height * a_weight + xsec_b.height * b_weight

                # The points of the surface vary linearly, not the shape. So, find the superellipse through its corners,
                # which are at 2^(-1/shape) of the half width and height. Each end counts in proportion to its size.
                b_share = (
                    xsec_b.width * b_weight / (width + 1e-100)
                    + xsec_b.height * b_weight / (height + 1e-100)
                ) / 2
                corner_ratio = 2 ** (1 / xsec_a.shape - 1 / xsec_b.shape)
                shape = 1 / (
                    1 / xsec_a.shape
                    - np.log(1 + b_share * (corner_ratio - 1)) / np.log(2)
                )

                new_xsecs.append(
                    FuselageXSec(
                        xyz_c=xsec_a.xyz_c * a_weight + xsec_b.xyz_c * b_weight,
                        xyz_normal=normal_a * a_weight + normal_b * b_weight,
                        width=width,
                        height=height,
                        shape=shape,
                        analysis_specific_options=xsec_a.analysis_specific_options,
                    )
                )

        new_xsecs.append(copy.copy(self.xsecs[-1]))

        return Fuselage(
            name=self.name,
            xsecs=new_xsecs,
            color=self.color,
            analysis_specific_options=self.analysis_specific_options,
        )

    def _compute_frames(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Compute the local frames of all cross-sections, without a jump from one to the next.

        They are those of `FuselageXSec.compute_frame()`, but that one jumps by 180 degrees about the x-axis where a
        body turns past vertical. Such frames are turned back here.

        Returns
        -------
        list[tuple[np.ndarray, np.ndarray, np.ndarray]]
            For each cross-section, a tuple of (xg_local, yg_local, zg_local).
        """
        frames = [xsec.compute_frame() for xsec in self.xsecs]
        for i in range(1, len(frames)):
            _, y_before, z_before = frames[i - 1]
            xg, yg, zg = frames[i]
            # Negative if the frames differ by more than 90 degrees about their x-axes. (If the x-axes are opposite,
            # it is zero, and there is no answer.)
            alignment = np.dot(y_before, yg) + np.dot(z_before, zg)
            sign = np.where(alignment < -1e-9, -1, 1)
            frames[i] = (xg, sign * yg, sign * zg)
        return frames

    def _get_outlines(self, theta: np.ndarray) -> list[np.ndarray]:
        """Get points on the perimeters of all cross-sections, as Nx3 arrays; see `FuselageXSec.get_3D_coordinates()`."""
        return [
            np.stack(xsec.get_3D_coordinates(theta, _frame=frame), axis=1)
            for xsec, frame in zip(self.xsecs, self._compute_frames())
        ]

    def _compute_frame_of_FuselageXSec(
        self, index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the local frame of a FuselageXSec, given its index in the Fuselage.xsecs list.

        Parameters
        ----------
        index : int
            The index of the FuselageXSec in the Fuselage.xsecs list.

        Returns
        -------
        xg_local : np.ndarray
            The x-axis of the local coordinate frame, in aircraft geometry axes.
        yg_local : np.ndarray
            The y-axis of the local coordinate frame, in aircraft geometry axes.
        zg_local : np.ndarray
            The z-axis of the local coordinate frame, in aircraft geometry axes.
        """
        import warnings

        warnings.warn(
            "Fuselage._compute_frame_of_FuselageXSec() is deprecated. "
            "Use FuselageXSec.compute_frame() instead.",
            DeprecationWarning,
            stacklevel=2,
        )

        return self.xsecs[index].compute_frame()


def _compute_frame_from_normal(
    xyz_normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute a right-handed frame of unit vectors, whose x-axis points along a given vector.

    The z-axis is as close as possible to the z-axis of the geometry axes, and the y-axis is
    horizontal. If the given vector is vertical (so any perpendicular direction is horizontal),
    the y-axis is that of the geometry axes.

    Parameters
    ----------
    xyz_normal : np.ndarray
        The direction of the x-axis, in geometry axes. Does not need to be a unit vector.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        A tuple of (xg_local, yg_local, zg_local), in geometry axes.
    """
    xg_local = xyz_normal / np.linalg.norm(xyz_normal)

    horizontal_norm_squared = xg_local[0] ** 2 + xg_local[1] ** 2
    is_vertical = horizontal_norm_squared < 1e-20
    horizontal_norm = np.where(is_vertical, 1, horizontal_norm_squared) ** 0.5
    yg_local = np.array(
        [
            np.where(is_vertical, 0, -xg_local[1] / horizontal_norm),
            np.where(is_vertical, 1, xg_local[0] / horizontal_norm),
            0,
        ]
    )

    zg_local = np.cross(xg_local, yg_local)

    return xg_local, yg_local, zg_local


class FuselageXSec(AeroSandboxObject):
    """
    A cross-section ("X-section") of a fuselage: its position, size and shape.
    """

    def __init__(
        self,
        xyz_c: np.ndarray | Sequence[float] | None = None,
        xyz_normal: np.ndarray | Sequence[float] | None = None,
        radius: Scalar | None = None,
        width: Scalar | None = None,
        height: Scalar | None = None,
        shape: float = 2.0,
        analysis_specific_options: dict[type, dict[str, Any]] | None = None,
    ):
        """
        Define a new Fuselage cross-section.

        Fuselage cross-sections are essentially a sketch on a 2D plane.

        * This plane is defined by a center point (`xyz_c`) and a normal vector
          (`xyz_normal`).

        * The cross-section is a superellipse shape, which is a generalization of a circle
          and a square.

            It is mathematically defined by three parameters, using `y` and `z` as the two
            axes. Note that `width` and `height` are the full extents of the cross-section
            (i.e., the cross-section spans from -width/2 to +width/2 in y, and from -height/2
            to +height/2 in z):

                abs(y / (width / 2)) ^ shape + abs(z / (height / 2)) ^ shape = 1

            See also: https://en.wikipedia.org/wiki/Superellipse

            There are some notable special cases:

            * A circle is a special case of a superellipse, where `shape = 2`.

            * A square is a special case of a superellipse, where `shape = Inf` (in practice,
              set this to some high value like 1000).

            * A diamond is a special case of a superellipse, where `shape = 1`.

        Must specify either `radius` or both `width` and `height`. Cannot specify both.

        Parameters
        ----------
        xyz_c : np.ndarray | Sequence[float] | None
            An array-like that represents the xyz-coordinates of the center of this fuselage
            cross-section, in geometry axes.
        xyz_normal : np.ndarray | Sequence[float] | None
            An array-like that represents the xyz-coordinates of the normal vector of this
            fuselage cross-section, in geometry axes.
        radius : Scalar | None
            Radius of the fuselage cross-section.
        width : Scalar | None
            Width of the fuselage cross-section.
        height : Scalar | None
            Height of the fuselage cross-section.
        shape : float
            A parameter that determines what shape the cross-section is. Should be in the
            range 1 < shape < infinity.

            In short, here's how to interpret this value:

            * shape=2 is a circle.

            * shape=1 is a diamond shape.

            * A high value of, say, 10, will get you a square-ish shape.

            To be more precise:

            * If the `shape` parameter is `s`, then the corresponding shape is the same as a
              level-set of a L^s norm in R^2.

            * Defined another way, if the `shape` parameter is `s`, then the shape is the
              solution to the equation:

                * x^s + y^s = 1 in the first quadrant (x>0, y>0); then mirrored for all four
                  quadrants.
        analysis_specific_options : dict[type, dict[str, Any]] | None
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

            This is more easily demonstrated / understood with an example:

            >>> analysis_specific_options = {
            >>>     "MyAnalysis": dict(
            >>>         my_option=1,
            >>>     )
            >>> }
        """
        ### Set defaults
        if xyz_c is None:
            xyz_c = np.array([0.0, 0.0, 0.0])
        if xyz_normal is None:
            xyz_normal = np.array([1.0, 0.0, 0.0])  # points backwards
        if analysis_specific_options is None:
            analysis_specific_options = {}

        ### Set width and height
        radius_specified = radius is not None
        width_height_specified = [(width is not None), (height is not None)]

        if radius_specified:
            if any(width_height_specified):
                raise ValueError(
                    "Cannot specify both `radius` and (`width`, `height`) parameters - must be one or the other."
                )

            self.width = 2 * radius
            self.height = 2 * radius

        else:
            if not all(width_height_specified):
                raise ValueError(
                    "Must specify either `radius` or both (`width`, `height`) parameters."
                )
            self.width = width
            self.height = height

        ### Initialize
        self.xyz_c = np.array(xyz_c)
        self.xyz_normal = np.array(xyz_normal)
        self.shape = shape
        self.analysis_specific_options = analysis_specific_options

    def __repr__(self) -> str:
        return f"FuselageXSec (xyz_c: {self.xyz_c}, width: {self.width}, height: {self.height}, shape: {self.shape})"

    def xsec_area(self):
        """
        Compute the FuselageXSec's cross-sectional (xsec) area.

        The computation method is a closed-form approximation for the area of a superellipse.
        The exact equation for the area of a superellipse with shape parameter `s` is:

            area = width * height * (gamma(1 + 1/s))^2 / gamma(1 + 2/s)

        where gamma() is the gamma function. CasADi has no gamma function, so we replace this area
        calculation with a closed-form approximation, where u = 1/s:

            area = width * height * exp(-u^2 / (6/pi^2 + 0.83477 * u^0.96716))

        This approximation has the following properties:

        * It is exact for the case of s = 1 (a diamond), and for the case of s = 2 (a circle).
          The two fitted constants come from these conditions.

        * It is exact in the limit where s -> infinity (a square), also in its first two
          derivatives by u.

        * In the range of sensible s values (1 < s < infinity), its error is less than 0.02%.

        * It always produces a positive area for any physically-meaningful value of s
          (s > 0). Its error is less than 1% down to s = 0.5.

        Returns
        -------
        Scalar
            The cross-sectional area of the FuselageXSec.
        """
        return self.width * self.height * self._area_shape_factor()

    def _area_shape_factor(self):
        """
        Return the ratio of the cross-sectional area to `width * height`; see `xsec_area()`.
        """
        u = 1 / self.shape
        return np.exp(
            -(u**2) / (6 / np.pi**2 + 0.8347679390349367 * u**0.9671618128218699)
        )

    def xsec_perimeter(self):
        """
        Compute the FuselageXSec's perimeter.

        ("Circumference" in the case of a circular cross-section.)

        The computation method is a closed-form approximation for the perimeter of a
        superellipse. The exact equation for the perimeter of a superellipse is quite long and
        is not repeated here for brevity; a Google search will bring it up. More importantly,
        this exact equation can only be represented as an infinite sum - not particularly
        useful for fast computation.

        We replace this exact equation with the following closed-form approximation obtained
        from symbolic regression:

        Imagine a superellipse centered on the origin of a 2D plane. Now, imagine that the
        superellipse is stretched such that the first quadrant (e.g., x>0, y>0) goes from
        (1, 0) to (0, h). Assume it has shape parameter s (where, as a reminder, s=1 is a
        diamond, s=2 is a circle, s=Inf is a square).

        Then, the perimeter of that single quadrant is:

            h + (((((s-0.88487077) * h + 0.2588574 / h) ^ exp(s / -0.90069205)) + h)
            + 0.09919785) ^ (-1.4812293 / s)

        See `AeroSandbox/studies/SuperellipseProperties` for details about how this was
        obtained.

        We can extrapolate from here to the general case of a superellipse, as shown in the
        code below.

        This approximation has the following properties:

        * For the s=1 case (diamond), the error is +0.2%.

        * For the s=2 case (circle), the error is -0.1%.

        * In the s -> infinity limit (square), the error is +0.1%.

        * These are for equal width and height. For other ratios, the error stays below 1%.

        Returns
        -------
        Scalar
            The perimeter of the FuselageXSec.
        """
        try:
            if self.width == 0:
                return 2 * self.height
            elif self.height == 0:
                return 2 * self.width
        except RuntimeError:  # Will error if width and height are optimization variables, as truthiness is indeterminate
            pass

        s = self.shape
        h = np.maximum(
            (self.width + 1e-16) / (self.height + 1e-16),
            (self.height + 1e-16) / (self.width + 1e-16),
        )
        nondim_quadrant_perimeter = h + (
            ((((s - 0.88487077) * h + 0.2588574 / h) ** np.exp(s / -0.90069205)) + h)
            + 0.09919785
        ) ** (-1.4812293 / s)
        perimeter = 2 * nondim_quadrant_perimeter * np.minimum(self.width, self.height)

        return np.where(
            self.width == 0,
            2 * self.height,
            np.where(self.height == 0, 2 * self.width, perimeter),
        )

    def compute_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the local coordinate frame of the FuselageXSec, in aircraft geometry axes.

        xg_local is aligned with the FuselageXSec's normal vector.

        zg_local is roughly aligned with the z-axis of the aircraft geometry axes, but
        projected onto the FuselageXSec's plane. (If the normal vector is vertical, yg_local
        is aligned with the y-axis of the aircraft geometry axes instead.)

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

    def get_3D_coordinates(
        self,
        theta: Vectorizable | None = None,
        _frame: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
        """
        Sample points from the perimeter of this FuselageXSec.

        Parameters
        ----------
        theta : Vectorizable | None
            Coordinate in the tangential-ish direction to sample points at. Given in the 2D
            FuselageXSec coordinate system, where:

            * y_2D points along the (global) y_g
            * z_2D points along the (global) z_g

            In other words, a value of:

            * theta=0     -> samples points from the right side of the FuselageXSec
            * theta=pi/2  -> samples points from the top of the FuselageXSec
            * theta=pi    -> samples points from the left side of the FuselageXSec
            * theta=3pi/2 -> samples points from the bottom of the FuselageXSec

        Returns
        -------
        tuple[Vectorizable, Vectorizable, Vectorizable]
            Points sampled from the perimeter of the FuselageXSec, as a [x, y, z] tuple.

            If theta is a float, then each of x, y, and z will be floats.

            If theta is an array, then x, y, and z will also be arrays of the same size.
        """
        ### Set defaults
        if theta is None:
            theta = np.linspace(0, 2 * np.pi, 60 + 1)[:-1]

        st = np.sin(np.mod(theta, 2 * np.pi))
        ct = np.cos(np.mod(theta, 2 * np.pi))

        y = (self.width / 2) * np.abs(ct) ** (2 / self.shape) * np.where(ct > 0, 1, -1)
        z = (self.height / 2) * np.abs(st) ** (2 / self.shape) * np.where(st > 0, 1, -1)

        _, yg_local, zg_local = self.compute_frame() if _frame is None else _frame

        return (
            self.xyz_c[0] + y * yg_local[0] + z * zg_local[0],
            self.xyz_c[1] + y * yg_local[1] + z * zg_local[1],
            self.xyz_c[2] + y * yg_local[2] + z * zg_local[2],
        )

    def equivalent_radius(
        self, preserve: Literal["area", "perimeter"] = "area"
    ) -> float:
        """
        Compute an equivalent radius for non-circular cross-sections.

        This may be necessary when doing analysis that uses axisymmetric assumptions.

        Can either hold area or perimeter fixed, depending on whether cross-sectional area or
        wetted area is more important.

        Parameters
        ----------
        preserve : Literal["area", "perimeter"]
            One of:

            * "area": holds the cross-sectional area constant

            * "perimeter": holds the cross-sectional perimeter (i.e., the wetted area of the
              Fuselage) constant

        Returns
        -------
        float
            An equivalent radius value.
        """
        if preserve == "area":
            return (self.xsec_area() / np.pi + 1e-16) ** 0.5
        elif preserve == "perimeter":
            return self.xsec_perimeter() / (2 * np.pi)
        else:
            raise ValueError("Bad value of `preserve`!")

    def translate(self, xyz: np.ndarray | Sequence[float]) -> "FuselageXSec":
        """
        Return a copy of this FuselageXSec that has been translated by `xyz`.

        Parameters
        ----------
        xyz : np.ndarray | Sequence[float]
            The amount to translate the FuselageXSec. Given as a 3-element NumPy vector.

        Returns
        -------
        FuselageXSec
            A copy of this FuselageXSec, translated by `xyz`.
        """
        new_xsec = copy.copy(self)
        new_xsec.xyz_c = new_xsec.xyz_c + np.array(xyz)
        return new_xsec


if __name__ == "__main__":
    fuse = Fuselage(
        xsecs=[
            FuselageXSec(
                xyz_c=[0, 0, 1],
                radius=0,
            ),
            FuselageXSec(xyz_c=[1, 0, 1], width=0.5, height=0.2, shape=5),
            FuselageXSec(
                xyz_c=[2, 0, 1],
                radius=0.2,
            ),
        ]
    ).translate([0, 0, 2])
    fuse.draw()
