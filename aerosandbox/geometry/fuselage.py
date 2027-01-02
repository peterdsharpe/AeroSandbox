from aerosandbox.common import _Default, _unexpected_arguments_error, _user_stacklevel
from aerosandbox import AeroSandboxObject
from typing import Any, Callable, Literal, Sequence, TYPE_CHECKING
import numpy as onp
import aerosandbox.numpy as np
import aerosandbox.geometry.mesh_utilities as mesh_utils
from aerosandbox.geometry.mesh_utilities import _MeshMethod
import copy
from aerosandbox.geometry._common import (
    _as_points,
    _check_kind,
    nonzero,
    share,
    square_root,
    stack_attribute,
)
from aerosandbox.numpy._dispatch import hold
from aerosandbox.numpy.typing import ArrayLike, Scalar, Vectorizable
from aerosandbox.geometry._loft import on_curve, on_pieces, blend
from aerosandbox.geometry._superellipse import (
    area_factor,
    blend_area,
    mixed_area_factor,
    outline_moments,
    perimeter_ratio,
    straight_loft_moments,
    straight_loft_skin_moments,
)

if TYPE_CHECKING:
    from aerosandbox.weights.mass_properties import MassProperties
    from aerosandbox.geometry.parts import Frame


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

    Between the cross-sections, the surface is straight (`loft="straight"`, the default) or smooth (`loft="smooth"`).
    """

    def __init__(
        self,
        name: str | None = "Untitled",
        xsecs: Sequence["FuselageXSec"] | None = None,
        color: str | tuple[float, float, float] | tuple[float, float, float, float] | None = None,
        analysis_specific_options: dict[type | str, dict[str, Any]] | None = None,
        *,
        frame: "Frame | None" = None,
        parts: Sequence | None = None,
        symmetric: bool | None = None,
        loft: Literal["straight", "smooth"] = "straight",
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

            This is more easily demonstrated / understood with an example:

            >>> analysis_specific_options = {
            >>>     asb.AeroBuildup: dict(
            >>>         nose_fineness_ratio=4,
            >>>     )
            >>> }
        frame : Frame | None
            Where the fuselage sits in its parent part, or in the airplane: see `asb.Frame`. The cross-sections are given
            in the axes of this frame. None (the default): at the origin of the parent, not turned.
        parts : Sequence | None
            Parts attached to the fuselage, which follow it: wings, fuselages, propulsors, volumes, and groups.
        symmetric : bool | None
            Whether the fuselage also has a mirror image about the airplane's XZ plane: a nacelle on each side. None
            (the default): as its parent part (a nacelle on a symmetric wing has one), which at the root of an airplane
            means no.
            With `True`, its `volume()`, `area_wetted()`, `area_projected()`, `area_base()` and `mass_properties()`
            include the mirror image, as a symmetric wing's measures do; `fineness_ratio()` is that of one body. The
            airplane's totals count each once: `airplane.fuselages` has the two as placed copies of their own.
        loft : Literal["straight", "smooth"]
            The surface between the cross-sections.

            * "straight" (the default): straight lines join the points of neighbouring cross-sections (a ruled
              surface), with a crease at each cross-section.

            * "smooth": the surface runs through every cross-section along cubic curves: a cubic Hermite interpolation
              of the sections, on knots spaced by the distances between the centers, whose tangent at a section is the
              mean of the slopes on both sides, each weighted by its squared length (on even spacing, the central
              difference). Its tangent is continuous across each
              section (C1, no crease), and each point depends on the 4 nearest sections. For any spacing, the curve
              leaves the straight line between two sections by less than 0.56 of the range of the values of the 4
              sections around it. Grade the spacing gently: next to a much shorter interval, a tangent follows the
              longer one. Through sections of an ellipsoid of revolution, a nose interval a quarter as long as the
              next gives a volume 4.3% low, against 1.1% on even spacing (and 7.5% for a straight loft). A section with `crease=True` makes the intervals next to it straight: at an end,
              the interval next to it; inside, a kink between two straight intervals. The curves beyond meet a
              straight interval tangentially. Give a step (two sections close together, with different sizes)
              `crease=True` on both of its sections, or the curves next to it round it off. Two sections at the same
              place (such as a flat end) make a flat face, and the curves on its sides end there, each in its own
              direction (by the same formula: no special case). At the nose and the tail, the curve is the
              parabola through the end and its neighbour, with the tangent there.

              The center, the normal, the up direction (`xyz_up`, if a section has one), the width and the height
              follow the curve, and the normal and the up direction are then made orthonormal. The exponent `shape`
              follows a cubic Hermite curve with limited tangents (`_loft.limited_curve()`, as a smooth wing's airfoils):
              C1, a steady change stays steady, and it never leaves the two (the curve of the other numbers can, and
              where a shape jumps, it would pass 1 or 0; a smooth step, flat at each section, made a staircase). The
              analyses, meshes, drawings and exports see the straight pieces of `subdivide_sections()`, at 4 pieces
              per interval. `volume()` and `area_wetted()` integrate along the curve itself, converged to rounding (by
              Gauss quadrature with 16 points per interval), and so does `mass_properties()` for the inside, exactly
              as `volume()`; its skin and line, and `area_projected()`, are those of the pieces.
              `signed_distance()` is exact: in the intervals that curve, for the surface the pieces approach (as
              1 / n^2 for n pieces), each cross-section of it a superellipse of the `shape` along the curve (as in
              `volume()`); in a straight interval (next to a crease), for the ruled surface of `loft="straight"`.
        """
        ### Set defaults
        if xsecs is None:
            xsecs: list["FuselageXSec"] = []
        if analysis_specific_options is None:
            analysis_specific_options = {}
        _check_kind(xsecs, "xsecs=", FuselageXSec)

        ### Initialize
        self.name = name
        self.xsecs = xsecs
        self.color = color
        self.analysis_specific_options = analysis_specific_options
        self.frame = frame
        self.parts: list = list(parts or [])
        self.symmetric = symmetric
        if loft not in ("straight", "smooth"):
            raise ValueError(f'`loft` must be "straight" or "smooth", not {loft!r}.')
        self.loft = loft

        if "xyz_le" in kwargs:
            import warnings

            warnings.warn(
                "The `xyz_le` argument of `Fuselage` is deprecated, and works until version 6. Use "
                "`Fuselage(...).translate(xyz)` instead.",
                DeprecationWarning,
                stacklevel=_user_stacklevel(),
            )
            xyz_le = kwargs.pop("xyz_le")
            self.xsecs = [xsec.translate(xyz_le) for xsec in self.xsecs]

        if kwargs:
            raise _unexpected_arguments_error(Fuselage, kwargs)

    # Objects from old files don't have these
    frame = None
    parts = ()
    symmetric = _Default(lambda self: False, compared_as_given=True)  # Not given (None): as its parent part; see `Wing.symmetric`
    loft = "straight"
    # A placed smooth fuselage is its straight pieces (see `subdivide_sections()`); this is the smooth fuselage as
    # placed, for what uses the curve itself, such as `volume()`. None for any other fuselage.
    _curve: "Fuselage | None" = None
    _private_data = ("_curve",)  # What files hold of these; see `AeroSandboxObject`

    def _placed(self, pose, mirror: bool, parent) -> list["Fuselage"]:
        """
        A copy of the fuselage in airplane axes (see `aerosandbox.geometry.parts`), and its mirror image if `mirror`.
        A turned fuselage gets an up direction on each cross-section, so that a cross-section of any outline turns with
        it.
        """
        from aerosandbox.geometry.parts import (
            _copy_without_tree,
            _frozen_copy,
            _put,
            _FLIP,
        )

        new = _copy_without_tree(self)
        _put(new, "symmetric", False)
        if pose is not None:
            if pose.axes is not None and len(new.xsecs):
                ups = new._stack_xsecs().compute_frame()[2]
            for i, (xsec, given) in enumerate(
                zip(new.xsecs, self.xsecs)
            ):  # One may be in two places
                _put(xsec, "xyz_c", pose.apply(given.xyz_c))
                if pose.axes is not None:
                    _put(xsec, "xyz_up", pose.turn(ups[i]))
                    _put(xsec, "xyz_normal", pose.turn(given.xyz_normal))
        copies = [new]
        if mirror:
            image = _frozen_copy(new)
            for xsec, placed in zip(image.xsecs, new.xsecs):
                _put(xsec, "xyz_c", placed.xyz_c * _FLIP)
                _put(xsec, "xyz_normal", placed.xyz_normal * _FLIP)
                if placed.xyz_up is not None:
                    _put(xsec, "xyz_up", placed.xyz_up * _FLIP)
            copies.append(image)
        if self.loft == "straight":
            return copies
        # The analyses see its straight pieces
        from aerosandbox.geometry._loft import PIECES

        pieces = self.subdivide_sections(PIECES)._placed(pose, mirror, parent)
        for piece, curve in zip(pieces, copies):
            _put(piece, "_curve", curve)
        return pieces

    def __repr__(self) -> str:
        n_xsecs = len(self.xsecs)
        return f"Fuselage '{self.name}' ({len(self.xsecs)} {'xsec' if n_xsecs == 1 else 'xsecs'})"

    def _add_loft(
        self,
        kind: Literal["linear", "ellipsoid-nose"],
        to_xsec: "FuselageXSec",
        from_xsec: "FuselageXSec | None" = None,
        n_points: int = 5,
        spacing: Callable[[float, float, int], np.ndarray] = np.cosspace,
    ) -> "Fuselage":
        raise NotImplementedError  # Function under construction! Private, until it works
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
        new_fuse = self.copy()
        for xsec in new_fuse.xsecs:
            xsec.xyz_c = xsec.xyz_c + np.array(xyz)
        return new_fuse

    def _stack_xsecs(self) -> "FuselageXSec":
        """Return all cross-sections as a single one, whose attributes are arrays with a value or a row for each."""
        stacked = FuselageXSec(
            xyz_c=stack_attribute(self.xsecs, "xyz_c"),
            xyz_normal=stack_attribute(self.xsecs, "xyz_normal"),
            width=stack_attribute(self.xsecs, "width"),
            height=stack_attribute(self.xsecs, "height"),
            shape=stack_attribute(self.xsecs, "shape"),
        )
        if any(xsec.xyz_up is not None for xsec in self.xsecs):
            # Those without an up direction get the one that they have without it
            stacked.xyz_up = np.stack(
                [np.array(xsec.compute_frame()[2]) for xsec in self.xsecs]
            )
        if any(xsec._blend is not None for xsec in self.xsecs):  # A superellipse is a blend of its shape with itself
            blends = [(x.shape, x.shape, 0.0, 0.0) if x._blend is None else x._blend for x in self.xsecs]
            stacked._blend = tuple(np.array([b[k] for b in blends]) for k in range(4))
        return stacked

    @on_curve
    def area_wetted(self) -> Scalar:
        """
        Return the wetted area of the fuselage.

        This is the area of the skin between the cross-sections. It includes a flat nose or tail
        only if that is modeled, with a cross-section of zero size at the same place.

        Returns
        -------
        float
            The wetted area of the fuselage.
        """
        xsecs = self._stack_xsecs()
        perimeters, middles, similar = _perimeters(xsecs)

        # The vectors between the centers, and their components normal to the xsecs
        separations = xsecs.xyz_c[1:] - xsecs.xyz_c[:-1]
        normals = xsecs.compute_frame()[0]
        normals = normals[:-1] + normals[1:]
        separations_squared = np.sum(separations**2, axis=1)
        normal_separations_squared = np.sum(separations * normals, axis=1) ** 2 / (
            np.sum(normals**2, axis=1) + 1e-16
        )

        # The distance that the skin moves inward from one xsec to the other. For a circle, this
        # radius is the radius. For any shape, it gives a flat end its exact area.
        radii = 2 * xsecs._area_over_perimeter()
        radius_changes = radii[:-1] - radii[1:]

        # The length of the skin, as a root-mean-square around the perimeter. (A tangential offset
        # of the centers adds half of its square, the mean of cos^2.)
        slant_lengths = square_root(
            (normal_separations_squared + separations_squared) / 2 + radius_changes**2
        )
        # Along it, the perimeter by Simpson's rule, with that of the outline halfway (`_perimeters()`). (Before
        # 5.0, the mean of the two: up to 20% more between very different shapes, and 1.8% from a circle to an ellipse
        # of 1 to 5, as the straight surface's outlines are shorter than the mean of its ends'.)
        mean = (perimeters[:-1] + perimeters[1:]) / 2
        if middles is not None:
            mean = np.where(similar, mean, (perimeters[:-1] + 4 * middles + perimeters[1:]) / 6)
        areas = mean * slant_lengths

        def skin(xsec, w):  # The same along the curve, where the radius changes as the curve blends it
            slope = blend(w, xsecs.xyz_c)
            normal = xsec.compute_frame()[0]
            return xsec.xsec_perimeter() * square_root(
                (np.sum(normal * slope, axis=-1) ** 2 + np.sum(slope**2, axis=-1)) / 2
                + blend(w, radii) ** 2
            )

        area = np.sum(self._integrate_on_curve(areas, skin))
        return 2 * area if self.symmetric else area

    @on_pieces
    def area_projected(
        self,
        type: Literal["XY", "xy", "top", "XZ", "xz", "side"] = "XY",
    ) -> Scalar:
        """
        Return the area of the fuselage as projected onto one of the principal planes.

        The cross-sections must run from one end to the other. If they fold back, as in a nacelle that
        is drawn with its inner duct, the inner part counts twice.

        This is exact for straight cylinders of elliptical cross-section, in any direction. Otherwise,
        the end that faces the plane is a smooth maximum of the projections of the cross-sections (see
        `_projected_area_and_x_moment()`): the projected area has no kink where two of them tie, but
        keeps the one where the fuselage turns through the plane.

        Parameters
        ----------
        type : Literal["XY", "xy", "top", "XZ", "xz", "side"]
            A string, which determines which principal plane to use for projection. One of:

            * "XY" (or "xy", "top"), in which case the projected area is onto the XY plane (i.e., top-down)

            * "XZ" (or "xz", "side"), in which case the projected area is onto the XZ plane (i.e., side-view)

        Returns
        -------
        float
            The projected area.
        """
        area = self._projected_area_and_x_moment(type)[0]
        return 2 * area if self.symmetric else area

    def _projected_area_and_x_moment(
        self, type: Literal["XY", "xy", "top", "XZ", "xz", "side"]
    ) -> tuple[float, float]:
        """
        Compute the area projected onto a principal plane, and its first moment about x = 0.

        The area is that of the side plus that of the end that faces the plane. This is exact for
        straight cylinders of elliptical cross-section, in any direction. For other shapes, the end is
        a smooth maximum of the projections of the cross-sections: their mean, weighted by exp(a / s),
        with s = 1% of their mean a. Seen along its axis, a body shows its largest cross-section, so a
        maximum belongs to the quantity, but its kink where two cross-sections tie would meet an
        optimizer. The smooth one is exact when all are equal, as for a cylinder, and lies between the
        mean and the largest: within a few s of the largest, and closer the more it stands out.
        Each projection is the area times |sin| of the angle between the cross-section's normal and the
        plane, which has a kink where the fuselage turns through the plane: a tilted cylinder looks the
        same tilted either way. In an optimization, the sign of each sin is that of the initial guess,
        held (the `Opti` warns if it differs at the solution), so that the projection is smooth there.
        (Arrays that JAX traces have no values: for them, |sin|.)

        Parameters
        ----------
        type : Literal["XY", "xy", "top", "XZ", "xz", "side"]
            The plane to project onto; see `area_projected()`.

        Returns
        -------
        tuple[float, float]
            A tuple of (area, x_moment).
        """
        normals = {"XY": 2, "xy": 2, "top": 2, "XZ": 1, "xz": 1, "side": 1}
        if type not in normals:
            raise ValueError(f"`type` must be one of {tuple(normals)}, not {type!r}.")
        normal = normals[type]

        xsecs = self._stack_xsecs()
        x = xsecs.xyz_c[:, 0]
        steps = xsecs.xyz_c[1:] - xsecs.xyz_c[:-1]
        xg, yg, zg = self._compute_frames()
        sizes, widths, heights = xsecs._size_and_proportions()

        def get_triangle_areas(ends: slice):
            """Halves of the parallelograms of the steps along the fuselage and the visible widths at one of their ends."""
            visible_width_squared = (
                widths[ends] * np.cross(steps, yg[ends])[:, normal]
            ) ** 2 + (heights[ends] * np.cross(steps, zg[ends])[:, normal]) ** 2
            return sizes[ends] * square_root(visible_width_squared) / 2

        a, b = get_triangle_areas(slice(None, -1)), get_triangle_areas(slice(1, None))
        side_area = np.sum(a + b)
        side_x_moment = np.sum(x[:-1] * (a + b) + steps[:, 0] * (a + 2 * b) / 3)

        # Which way each cross-section faces the plane: held in an optimization, so that the projection has no kink
        sides = hold(
            lambda n: np.where(n < 0, -1.0, 1.0),
            xg[:, normal],
            message=f"which way the cross-sections of the fuselage '{self.name}' face the plane {type}",
        )
        ends = xsecs.xsec_area() * xg[:, normal] * sides
        mean = np.mean(ends)
        # The largest cancels out, also in the derivatives. It only keeps the exponentials in the range of floats.
        weights = np.exp((ends - np.max(ends)) / (0.01 * nonzero(mean)))
        end_area = np.sum(weights * ends) / np.sum(weights)
        end_x = np.sum(ends * x) / nonzero(np.sum(ends))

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
        area = self.xsecs[-1].xsec_area()
        return 2 * area if self.symmetric else area

    def fineness_ratio(
        self,
        assumed_shape: Literal["cylinder", "sears-haack", "sears_haack"] = "cylinder",
    ) -> float:
        """
        Approximate the fineness ratio using the volume and length.

        The fineness ratio of a fuselage is defined as:

            FR = length / max_diameter

        Parameters
        ----------
        assumed_shape : Literal["cylinder", "sears-haack", "sears_haack"]
            A string, which determines the assumed shape of the fuselage for the
            approximation. One of:

            * "cylinder", in which case the fuselage is assumed to have a cylindrical shape.

            * "sears-haack" (or "sears_haack"), in which case the fuselage is assumed to have Sears-Haack
              fuselage shape.

        Returns
        -------
        float
            An approximate value of the fuselage's fineness ratio.
        """
        volume = self.volume() / (2 if self.symmetric else 1)  # Of one body
        if assumed_shape == "cylinder":
            return np.sqrt(self.length() ** 3 / volume * np.pi / 4)
        elif assumed_shape in ("sears-haack", "sears_haack"):
            length = self.length()

            r_max = np.sqrt(volume / length / (3 * np.pi**2 / 16))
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

    @on_curve
    def volume(self, *, per_section: bool = False) -> Vectorizable:
        """
        Compute the volume of the Fuselage.

        Parameters
        ----------
        per_section : bool
            A boolean. If False, returns the total volume. If True, returns an array of volumes
            for each of the `n-1` lofted sections (between the `n` fuselage cross-sections in
            fuselage.xsec).

        Returns
        -------
        float | np.ndarray
            The computed volume, with the cross-sections' areas of `xsec_area()`. Of a smooth loft, where it curves,
            that of its curved surface (to rounding; see `_moments_of_curve()`), as `mass_properties(density=1).mass`;
            not that of the 4 straight pieces per section that `mesh_body()` draws.
        """
        xsecs = self._stack_xsecs()
        xg, yg, zg = self._compute_frames()
        # Along each section, the outline is (1 - t) P0 + t P1 of the outlines of its xsecs (P = C + U c + V e, see
        # `_superellipse`), so its area vector is quadratic in t, (1 - t)^2 A0 + 2 t (1 - t) A01 + t^2 A1, and this
        # integral of it is exact. The mixed term is A01 = (w0 h1 y0 x z1 + w1 h0 y1 x z0) / 2 times the mixed factor
        # gamma(1 + 1/s0) gamma(1 + 1/s1) / gamma(1 + 1/s0 + 1/s1), the area's factor where the shapes are equal (and of
        # each pair of superellipses of blends; see `_mixed_areas()`).
        area_vectors = xsecs.xsec_area()[:, None] * xg
        first_second, second_first = _mixed_areas(xsecs)
        cross_terms = first_second[:, None] * np.cross(yg[:-1], zg[1:]) + second_first[:, None] * np.cross(yg[1:], zg[:-1])
        sectional_volumes = (
            np.sum(
                (xsecs.xyz_c[1:] - xsecs.xyz_c[:-1])
                * (area_vectors[:-1] + area_vectors[1:] + cross_terms / 2),
                axis=1,
            )
            / 3
        )
        moments = self._moments_of_curve() if self.loft == "smooth" else {}
        if moments:  # The sections that curve: of the curved surface (along the normals, as the others)
            sectional_volumes = np.stack(
                [moments[i][0] if i in moments else sectional_volumes[i] for i in range(len(self.xsecs) - 1)]
            )
        volume = np.sum(sectional_volumes)

        # The volume is positive in total, no matter whether the xsecs are given from nose to tail
        # or from tail to nose, and whether their normal vectors point forward or backward.
        sign = np.where(volume < 0, -1, 1)
        if per_section:  # Of one body, as a wing's
            return sign * sectional_volumes
        return sign * volume * (2 if self.symmetric else 1)

    @on_curve
    def mass_properties(
        self,
        density: Scalar = 0.0,
        areal_density: Scalar = 0.0,
        linear_density: Scalar = 0.0,
    ) -> "MassProperties":
        """
        Compute the mass, center of gravity, and inertia of the fuselage from its shape.

        The mass is the sum of up to three parts, each with a uniform density: a solid inside, a
        skin, and a line through the centers of the cross-sections (e.g., a boom or wiring). The
        shape has straight lines between the points of the cross-sections at the same angle, as `mesh_body()` draws
        them. The inside is exact, in closed form (the volume that of `volume()`), and so is the line. The skin is a
        quadrature of its area element (see `_superellipse.straight_loft_skin_moments()`): within 1e-8 of the exact
        values for equal shapes from 0.7 to inf (a box), and 5e-8 between very different shapes, such as 0.7 and 100
        (the largest errors measured: 5.8e-9 at shape 15, and 4.7e-8). All are smooth in every parameter. For a smooth loft, the inside is that of its curved surface where
        it curves (to rounding), and the skin and the line are those of its straight pieces (4 per section, as
        `mesh_body()` draws them).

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
        from aerosandbox.weights.mass_properties_of_shapes import (
            _mass_properties_from_moments,
            _moments_of_polyline,
            _with_mirror_image,
        )

        has_inside = not (np.is_number(density) and np.all(density == 0))
        has_area = not (np.is_number(areal_density) and np.all(areal_density == 0))
        has_line = not (np.is_number(linear_density) and np.all(linear_density == 0))
        has_skin = has_area or has_line
        name = f"Fuselage '{self.name}'"
        if len(self.xsecs) < 2:
            raise ValueError(f"{name} needs at least 2 cross-sections to have a mass.")
        moments = self._moments_of_curve() if self.loft == "smooth" else {}
        if moments:  # The inside, of the curved surface where it curves; the skin and the line, of the pieces
            from aerosandbox.geometry._loft import PIECES

            parts = []
            if has_inside:
                straight = [0.0 if i in moments else 1.0 for i in range(len(self.xsecs) - 1)]
                totals = self._moments_of_straight_sections(np.array(straight))[0]
                totals = [t + sum(m[k] for m in moments.values()) for k, t in enumerate(totals)]
                sign = np.where(totals[0] < 0, -1, 1)  # Positive, however the cross-sections run
                inside = _mass_properties_from_moments([density * sign * f for f in totals], self.xsecs[0].xyz_c)
                parts.append(_with_mirror_image(inside) if self.symmetric else inside)  # The pieces mirror their own
            if not parts or has_skin:
                parts.append(self.subdivide_sections(PIECES).mass_properties(
                    density=0.0, areal_density=areal_density, linear_density=linear_density
                ))
            return sum(parts[1:], parts[0])

        zero = [0.0] * 10
        volume, volume_scale = self._moments_of_straight_sections() if has_inside else (zero, 0.0)
        centers = self._stack_xsecs().xyz_c
        centers = centers - centers[0]
        blended = self._blended_loft()
        if not has_area:
            skin = zero
        elif blended is None:
            skin = straight_loft_skin_moments(*self._loft_axes())
        else:
            centers_, yg, zg, blend_ = blended
            skin = straight_loft_skin_moments(centers_, yg, zg, None, blend=blend_)
        line = _moments_of_polyline(centers) if has_line else zero
        sign = np.where(volume[0] < 0, -1, 1)  # Positive, however the cross-sections run
        totals = [density * sign * v + areal_density * a + linear_density * l for v, a, l in zip(volume, skin, line)]
        # What the mass would be if no parts of the volume canceled, as they do for a flat plate
        scale = density * volume_scale + areal_density * skin[0] + linear_density * line[0]
        if not np.is_symbolic(totals[0]) and np.any(np.abs(totals[0]) <= 1e-12 * np.abs(scale)):
            raise ValueError(
                f"{name} has a mass of zero, and so no center of gravity. Give a nonzero `density` "
                "(if it has a volume), `areal_density`, or `linear_density`."
            )
        mass_props = _mass_properties_from_moments(totals, self.xsecs[0].xyz_c)
        return _with_mirror_image(mass_props) if self.symmetric else mass_props

    def _loft_axes(self) -> tuple:
        """
        The centers of the cross-sections, relative to that of the first, their half widths and heights times their
        axes, and their shapes, as `_superellipse.straight_loft_moments()` takes them: arrays with a row for each.
        """
        xsecs = self._stack_xsecs()
        _, yg, zg = self._compute_frames()
        widths: Any = xsecs.width  # Arrays, with a value for each cross-section
        heights: Any = xsecs.height
        return (
            xsecs.xyz_c - xsecs.xyz_c[0],
            yg * widths[:, None] / 2,
            zg * heights[:, None] / 2,
            xsecs.shape * np.ones(len(self.xsecs)),
        )

    def _moments_of_straight_sections(self, include: np.ndarray | None = None) -> tuple[list, Any]:
        """
        The integrals of 1, x, y, z, x^2, y^2, z^2, xy, yz, xz over the volume of the straight loft between the
        cross-sections (only of the sections where `include` is 1, if given), relative to the center of the first
        cross-section, of either sign, exactly; and the sum of the sections' volumes' absolute values. See
        `_superellipse.straight_loft_moments()`.
        """
        blended = self._blended_loft()
        if blended is None:
            return straight_loft_moments(*self._loft_axes(), include=include)
        centers, yg, zg, blend_ = blended
        return straight_loft_moments(centers, yg, zg, None, include, blend_)

    def _blended_loft(self) -> tuple | None:
        """
        As `_loft_axes()`, for cross-sections some of which blend two superellipses (see `FuselageXSec._blend`): the
        centers, the axes of the width and the height (of unit length), and the `blend` of
        `_superellipse.straight_loft_moments()`, the two shapes of each and half the widths and heights of each;
        None if all are superellipses.
        """
        if all(xsec._blend is None for xsec in self.xsecs):
            return None
        xsecs = self._stack_xsecs()
        _, yg, zg = self._compute_frames()
        shapes, widths, heights = xsecs._terms()
        half = [[x / 2 for x in sizes] for sizes in (widths, heights)]
        return xsecs.xyz_c - xsecs.xyz_c[0], yg, zg, (shapes[0], shapes[1], *half)

    def signed_distance(
        self, points: ArrayLike, *, split_ends: bool = False
    ) -> np.ndarray:
        """
        Return how far points are from the surface: positive outside of the fuselage, and negative inside.

        See `Airplane.signed_distance()` for how to use it, and how accurate it is.

        Parameters
        ----------
        points : ArrayLike
            Points in geometry axes [m], as an array of shape (..., 3).
        split_ends : bool
            For fitting things inside: instead, an array (..., 3) of three signed distances: to the side wall (the
            surface without its two end faces; steps stay in it), and to the planes of the first and the last
            cross-section, each positive on the side away from the body. Inside, their maximum is the distance; at
            the rim of an end face, where the closest point switches between the face and the side wall, the distance
            has a kink, and each of the three is smooth there. So "at least `c` deep" is `signed_distance(p,
            split_ends=True) <= -c`, three constraints, which an optimizer solves where one stalls at the rim.
            Outside, their maximum has the right sign but is not the distance: to keep things away, use the
            distance itself. A closed end (a cross-section of zero size) keeps its plane: a valid constraint that
            the side wall makes redundant.
            It needs the whole part on one side of the plane of each end (not so where a wing turns back by more
            than 90 degrees, such as a C-wing or an inward-canted winglet), and raises a `ValueError` where it is not.
            It checks this on the values of the geometry: for unknowns of an `Opti`, on their initial guess, and for
            arrays that JAX traces, not at all. So with unknowns, it must hold for all the geometries that the
            optimizer goes through.

        Returns
        -------
        np.ndarray
            The distances [m], as an array of shape (...), or (..., 3) with `split_ends`.
        """

        if self._curve is not None:  # The pieces of a placed smooth fuselage: the distance to its curve
            return self._curve.signed_distance(points, split_ends=split_ends)

        def dot(a, b):
            return np.sum(a * b, axis=-1)

        from aerosandbox.geometry._signed_distance import (
            _BlendedSuperellipses,
            _Curve,
            _curve_coefficients,
            _Loft,
            _Superellipses,
            signed_distance_to_loft,
        )

        points = _as_points(points)
        if len(self.xsecs) < 2:
            raise ValueError(
                f"Fuselage '{self.name}' needs at least two cross-sections to have a surface."
            )
        xsecs = self._stack_xsecs()
        normals, yg, zg = xsecs.compute_frame()
        steps = xsecs.xyz_c[1:] - xsecs.xyz_c[:-1]
        known_steps = [np.known_value(step) for step in steps]
        has_length = [k is None or bool(np.any(k != 0)) for k in known_steps]
        curve = None
        loft_curve = self._curve_of_loft()
        if loft_curve is not None and any(loft_curve[1]):
            curved = [c and h for c, h in zip(loft_curve[1], has_length)]
            shapes = xsecs.shape * np.ones(len(self.xsecs))
            differences = [  # Of the shapes at both ends of each curved section: else, it changes along it
                np.known_value(shapes[i + 1] - shapes[i]) for i in [i for i, c in enumerate(curved) if c]
            ]
            up = 0 * xsecs.xyz_c if xsecs.xyz_up is None else xsecs.xyz_up
            curve = _Curve(
                "fuselage",
                curved,
                np.concatenate([  # And the limited tangents of the shape (`_loft.limited_curve()`)
                    _curve_coefficients(*loft_curve, len(self.xsecs) - 1),
                    np.stack([np.stack(_limited_pair(loft_curve, i, shapes)) for i in range(len(self.xsecs) - 1)]),
                ], axis=1),
                np.concatenate(
                    [xsecs.xyz_c, normals, up, np.stack([xsecs.width, xsecs.height], axis=1) / 2, np.reshape(shapes, (-1, 1))],
                    axis=1,
                ),
                shared=all(d is not None and d == 0 for d in differences),
                has_up=xsecs.xyz_up is not None,
            )
        shapes = xsecs.shape * np.ones(len(self.xsecs))
        curves, u_axes, v_axes = _Superellipses(shapes), yg * xsecs.width[:, None] / 2, zg * xsecs.height[:, None] / 2
        if xsecs._blend is not None:  # Blends of two superellipses (see `FuselageXSec._blend`, `_BlendedSuperellipses`)
            (shape_a, shape_b), widths, heights = xsecs._terms()
            curves = _BlendedSuperellipses(shapes, (shape_a, shape_b, *(x / 2 for x in (*widths, *heights))))
            u_axes, v_axes = yg, zg
        loft = _Loft(
            origins=xsecs.xyz_c,
            u_axes=u_axes,
            v_axes=v_axes,
            normals=normals,
            curves=curves,
            has_length=has_length,
            curve=curve,
        )
        return signed_distance_to_loft(points, loft, split_ends)

    @on_pieces
    def x_centroid_projected(
        self,
        type: Literal["XY", "xy", "top", "XZ", "xz", "side"] = "XY",
    ) -> Scalar:
        """
        Return the x_g coordinate of the centroid of the planform area.

        Parameters
        ----------
        type : Literal["XY", "xy", "top", "XZ", "xz", "side"]
            A string, which determines which principal plane to use for projection. One of:

            * "XY" (or "xy", "top"), in which case the projected area is onto the XY plane (i.e., top-down)

            * "XZ" (or "xz", "side"), in which case the projected area is onto the XZ plane (i.e., side-view)

        Returns
        -------
        float
            The x_g coordinate of the centroid.
        """
        area, x_moment = self._projected_area_and_x_moment(type)
        return x_moment / area

    @on_pieces
    def mesh_body(
        self,
        method: _MeshMethod = "quad",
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

        if method not in ("quad", "tri"):
            raise ValueError(f'`method` must be "quad" or "tri", not {method!r}.')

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

        return points, np.array(faces)

    @on_pieces
    def _closed_skin(self, size: float) -> tuple[np.ndarray, Callable, np.ndarray]:
        """
        Return triangles that cover this fuselage, a function that computes their points, and for each triangle, -1 on
        the flat end of the first cross-section, 1 on that of the last, 0 elsewhere; see `ClosedSurface`.

        Parameters
        ----------
        size : float
            About how far apart the points are around the fuselage [m].
        """

        def stack_xsecs(fuselage: "Fuselage") -> "FuselageXSec":  # With flat ends
            fuselage = copy.copy(fuselage)
            ends = [copy.copy(fuselage.xsecs[i]) for i in (0, -1)]
            for xsec in ends:
                xsec.width, xsec.height = 0 * xsec.width, 0 * xsec.height
            fuselage.xsecs = [ends[0], *fuselage.xsecs, ends[1]]
            return fuselage._stack_xsecs()

        xsecs = stack_xsecs(self)
        centers, *dimensions = (
            np.get_value(x)
            for x in (xsecs.xyz_c, xsecs.width, xsecs.height, xsecs.shape)
        )

        ### Rings of points. The larger they are, the more points they have.
        lengths = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        lengths += np.max(np.abs(np.diff(dimensions[:2], axis=1)), axis=0) / 2
        n = np.maximum(np.ceil(lengths / (mesh_utils._STRETCH * size)), 1).astype(int)
        stations = np.concatenate([i + np.arange(m) / m for i, m in enumerate(n)])
        rings, positions, cosines, sines, total = [], [], [], [], 0
        angles = np.linspace(0, np.pi / 2, 200)
        for station in np.append(stations, len(n)):
            i = np.arange(len(n) + 1)
            width, height, shape = (np.interp(station, i, x) for x in dimensions)

            def get_superellipse(angles):
                y, z = (
                    np.round(np.abs(f(angles)), 15) for f in (np.cos, np.sin)
                )  # 0, not 1e-16, at the ends of a quarter
                radius = (y**shape + z**shape) ** (-1 / shape)
                return y * radius, z * radius

            y, z = get_superellipse(angles)
            arc = np.hypot(width * np.diff(y), height * np.diff(z)) / 2
            arc = np.append(0, np.cumsum(arc))
            m = int(np.maximum(np.ceil(arc[-1] / size), 2))
            a = np.interp(np.linspace(0, arc[-1], m + 1), arc, angles)
            a = np.concatenate(
                [a, np.pi - a[-2::-1], np.pi + a[1:], 2 * np.pi - a[-2::-1]]
            )
            y, z = get_superellipse(a)
            cosines.append(np.sign(np.cos(a)) * y ** (shape / 2))
            sines.append(np.sign(np.sin(a)) * z ** (shape / 2))
            rings.append(total + np.arange(len(a)))
            positions.append(np.linspace(0, 1, len(a)))
            total += len(a)
        faces = [
            mesh_utils._zip_rows(rings[i], rings[i + 1], positions[i], positions[i + 1])
            for i in range(len(rings) - 1)
        ]
        cosines, sines = np.concatenate(cosines), np.concatenate(sines)
        stations = np.repeat(np.append(stations, len(n)), [len(ring) for ring in rings])
        section = np.minimum(stations.astype(int), len(n) - 1)
        fraction = (stations - section)[:, None]

        def get_points(fuselage: "Fuselage") -> np.ndarray:
            xsecs = stack_xsecs(fuselage)
            _, y_axis, z_axis = _without_jumps(*xsecs.compute_frame())

            def on_ring(i):
                y, z = _outline([[x[i] for x in terms] for terms in xsecs._terms()], cosines, sines)
                return xsecs.xyz_c[i] + y[:, None] * y_axis[i] + z[:, None] * z_axis[i]

            return (1 - fraction) * on_ring(section) + fraction * on_ring(section + 1)

        ends = np.concatenate(  # The first n[0] and last n[-1] gaps between rings are the flat ends
            [np.full(len(f), int(i >= len(faces) - n[-1]) - int(i < n[0])) for i, f in enumerate(faces)]
        )
        return np.concatenate(faces), get_points, ends

    @on_pieces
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
        for name, value in {"y_nondim": y_nondim, "z_nondim": z_nondim}.items():
            if np.ndim(value) > 0 and np.length(value) != len(self.xsecs):
                raise ValueError(
                    f"If `{name}` is an iterable, it should be the same length as `Fuselage.xsecs` ({len(self.xsecs)})."
                )

        xsecs = self._stack_xsecs()
        _, yg, zg = self._compute_frames()
        y = np.array(y_nondim) * xsecs.width / 2
        z = np.array(z_nondim) * xsecs.height / 2
        return list(xsecs.xyz_c + y[:, None] * yg + z[:, None] * zg)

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

        Where two cross-sections have the same axes (width and height in the same directions), the new ones between them
        lie on the straight surface between them, so the pieces have the same surface, volume, mass and distance as the
        whole (to rounding). (Where the axes turn, the new ones are planar, in the axes between, and the surface of the
        pieces differs from the whole's, as a wing's does where its twist changes.) Between two of different shapes, the
        straight surface's cross-sections are not superellipses: each new one blends the two, each with its part of the
        width and of the height there, in all that reads it (its `shape` is the superellipse through its corners, which
        OpenVSP files get; setting `shape` makes it that superellipse). Such a blend can't be a cross-section of a
        smooth loft, whose surface is superellipses, beside a part that curves: there, it raises a `ValueError`.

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
        if self._curve is not None:  # The pieces of a placed smooth fuselage: as many per interval of its curve
            from aerosandbox.geometry._loft import PIECES

            return self._curve.subdivide_sections(max(ratio, PIECES), spacing_function)

        new_xsecs = []
        length_fractions_along_section = spacing_function(0, 1, ratio + 1)[:-1]

        stacked = self._stack_xsecs()
        normals = stacked.compute_frame()[0]
        ups = stacked.xyz_up
        curve = self._curve_of_loft()
        stacked.xyz_normal = normals
        source = self.copy()  # Of which the new one is made, so that it shares nothing with this one

        for i, (xsec_a, xsec_b) in enumerate(zip(source.xsecs[:-1], source.xsecs[1:])):
            # Between different shapes, the outlines of the straight surface are blends of both. The points of the
            # surface vary linearly, not the shape: so each piece's is the superellipse through its corners, of the one
            # shape where there is one (where both ends have it, or the other end is a point, which has no shape)
            one_shape = None
            plan = None
            if xsec_a._blend is None and xsec_b._blend is None and onp.all(_known_same(xsec_a.shape, xsec_b.shape)):
                one_shape = 1 / (1 / xsec_a.shape)  # (As the corners' formula gives it)
            elif not (curve is not None and curve[1][i]):
                points = _is_point(xsec_a), _is_point(xsec_b)
                plan = _blend_plan(xsec_a, xsec_b, points)
                if any(points):
                    one_shape = 1 / (1 / (xsec_b.shape if points[0] else xsec_a.shape))
            for s in length_fractions_along_section:
                if s == 0:
                    new_xsecs.append(xsec_a)
                    continue

                if curve is not None and curve[1][i]:
                    new_xsecs.append(source._xsec_on_curve(curve, i, s, stacked))
                    continue

                a_weight = 1 - s
                b_weight = s
                width = xsec_a.width * a_weight + xsec_b.width * b_weight
                height = xsec_a.height * a_weight + xsec_b.height * b_weight

                shape = one_shape if one_shape is not None else _corner_shape(
                    xsec_a.shape, xsec_b.shape, xsec_a.width, xsec_b.width, xsec_a.height, xsec_b.height, b_weight
                )

                piece = (FuselageXSec if plan is None else _FuselageXSecOfLoft)(
                    xyz_c=xsec_a.xyz_c * a_weight + xsec_b.xyz_c * b_weight,
                    xyz_normal=normals[i] * a_weight + normals[i + 1] * b_weight,
                    width=width,
                    height=height,
                    shape=shape,
                    xyz_up=None
                    if ups is None
                    else ups[i] * a_weight + ups[i + 1] * b_weight,
                    analysis_specific_options=xsec_a.analysis_specific_options,
                )
                if plan is not None:  # The width and height of the second shape: linear in those of both ends
                    first, second, (width_a, height_a), (width_b, height_b) = plan
                    piece._blend = (
                        first,
                        second,
                        width_a * a_weight + width_b * b_weight,
                        height_a * a_weight + height_b * b_weight,
                    )
                new_xsecs.append(piece)

        new_xsecs.append(source.xsecs[-1])

        return Fuselage(
            name=source.name,
            xsecs=new_xsecs,
            color=source.color,
            analysis_specific_options=source.analysis_specific_options,
            symmetric=vars(source).get("symmetric"),  # As given, so that its measures count the mirror image, too
        )

    def _curve_of_loft(self) -> tuple | None:
        """
        For a smooth loft, the squared knot length of each section (interval) and which sections curve, the arguments
        of `aerosandbox.geometry._loft.weights()`; None for a straight one.
        """
        if self.loft != "smooth":
            return None
        from aerosandbox.geometry._loft import curved_intervals

        curved = curved_intervals([xsec.crease for xsec in self.xsecs])
        for i, xsec in enumerate(self.xsecs):
            if xsec._blend is not None and any(curved[max(i - 1, 0) : i + 1]):
                raise ValueError(
                    f"Cross-section {i} of the smooth fuselage '{self.name}' blends two superellipses (it comes from "
                    "`subdivide_sections()` between two shapes), and a smooth loft has a superellipse at each point of "
                    "its curve. Set its `shape`, which makes it a superellipse, or give it `crease=True`, which makes "
                    "the surface on both sides of it straight."
                )
        h2 = [np.sum((b.xyz_c - a.xyz_c) ** 2) for a, b in zip(self.xsecs[:-1], self.xsecs[1:])]
        return h2, curved

    def _xsec_on_curve(
        self, curve: tuple, index: int, u, stacked: "FuselageXSec"
    ) -> "FuselageXSec":
        """
        The cross-section at the fraction `u` of the section `index` of a smooth loft (see `_curve_of_loft()`); for an
        array of fractions, one whose numbers are arrays with a value or a row for each. `stacked`: the
        cross-sections, stacked by `_stack_xsecs()`, with their unit normals.
        """
        from aerosandbox.geometry._loft import limited_curve, weights

        w = weights(*curve, index, u)
        return FuselageXSec(
            xyz_c=blend(w, stacked.xyz_c),
            xyz_normal=blend(w, stacked.xyz_normal),
            width=blend(w, stacked.width),
            height=blend(w, stacked.height),
            shape=limited_curve(*curve, index, u, stacked.shape * np.ones(len(self.xsecs))),  # See `limited_curve()`
            xyz_up=None if stacked.xyz_up is None else blend(w, stacked.xyz_up),
            analysis_specific_options=self.xsecs[index].analysis_specific_options,
        )

    def _integrate_on_curve(self, sectional, integrand: Callable):
        """
        A value for each section, as `sectional`, but for the sections of a smooth loft that curve, the integral of
        `integrand(xsec, w)` along them by the fraction of the section, where `xsec` is the cross-section at a point
        of the curve, and `w` the weights of the cross-sections in its derivative by that fraction. By Gauss
        quadrature (`_loft.GAUSS_NODES`), converged to rounding.
        """
        curve = self._curve_of_loft()
        if curve is None or not any(curve[1]):
            return sectional
        from aerosandbox.geometry._loft import GAUSS_NODES, GAUSS_WEIGHTS, weights

        stacked = self._stack_xsecs()
        stacked.xyz_normal = stacked.compute_frame()[0]
        values = []
        for i, curved in enumerate(curve[1]):
            if not curved:
                values.append(sectional[i])
                continue
            xsecs = self._xsec_on_curve(curve, i, GAUSS_NODES, stacked)
            w = weights(*curve, i, GAUSS_NODES, derivative=True)
            values.append(np.sum(GAUSS_WEIGHTS * integrand(xsecs, w)))
        return np.stack(values)

    def _moments_of_curve(self, n_nodes: int = 0) -> dict[int, list]:
        """
        For each section of a smooth loft that curves, the integrals of 1, x, y, z, x^2, y^2, z^2, xy, yz, xz over the
        volume that its curved surface encloses, relative to the center of the first cross-section, as {section: [the
        10]}, of either sign. The surface is that of `signed_distance()` (see `_signed_distance._Curve`), the limit of
        the straight pieces of `subdivide_sections()`, whose cross-sections are superellipses of the blended shape,
        with their exact moments (`_superellipse.outline_moments()`; the area that of `xsec_area()`, as in `volume()`).
        As `Wing._moments_of_curve()` integrates them, by `_loft.section_integrals()`.
        """
        from aerosandbox.geometry._loft import GAUSS_NODES, GAUSS_WEIGHTS, cross, dot, section_integrals, limited_curve, unit, weights

        loft_curve = self._curve_of_loft()
        assert loft_curve is not None
        h2, bends = loft_curve
        xsecs = self._stack_xsecs()
        steps = [np.known_value(xsecs.xyz_c[i + 1] - xsecs.xyz_c[i]) for i in range(len(self.xsecs) - 1)]
        curved = [c and (k is None or bool(np.any(k != 0))) for c, k in zip(loft_curve[1], steps)]
        if not any(curved):
            return {}
        normals = xsecs.compute_frame()[0]
        origin = xsecs.xyz_c[0]
        centers = [xsecs.xyz_c[:, k] - origin[k] for k in range(3)]
        normals = [normals[:, k] for k in range(3)]
        ups = None if xsecs.xyz_up is None else [xsecs.xyz_up[:, k] for k in range(3)]
        shapes = xsecs.shape * np.ones(len(self.xsecs))
        nodes, node_weights = GAUSS_NODES, GAUSS_WEIGHTS
        if n_nodes:  # (To check the convergence)
            nodes, node_weights = onp.polynomial.legendre.leggauss(n_nodes)
            nodes, node_weights = (nodes + 1) / 2, node_weights / 2

        def integrals(i: int) -> list:
            w = [weights(h2, bends, i, nodes, derivative=d) for d in range(2)]
            o, x = ([[blend(w[d], c) for c in values] for d in range(2)] for values in (centers, normals))
            x = unit(*x)
            if ups is None:  # Horizontal, as in `_compute_frame_from_normal()`
                y = [[-a[1], a[0], 0 * a[0]] for a in x]
                vertical = dot(y[0], y[0]) < 1e-20
                y = list(unit(*([np.where(vertical, float(k == 1), a[k]) for k in range(3)] for a in y)))
                y[1] = [np.where(vertical, 0.0, a) for a in y[1]]
                z = cross(x[0], y[0]), [a + b for a, b in zip(cross(x[1], y[0]), cross(x[0], y[1]))]
            else:
                up = [[blend(w[d], c) for c in ups] for d in range(2)]
                along = dot(up[0], x[0]), dot(up[1], x[0]) + dot(up[0], x[1])
                z = unit(
                    [a - along[0] * b for a, b in zip(up[0], x[0])],
                    [a - along[1] * b - along[0] * c for a, b, c in zip(up[1], x[0], x[1])],
                )
                y = cross(z[0], x[0]), [a + b for a, b in zip(cross(z[1], x[0]), cross(z[0], x[1]))]
            (hw, hw1), (hh, hh1) = ([blend(w[d], size) / 2 for d in range(2)] for size in (xsecs.width, xsecs.height))
            u = [hw * a for a in y[0]], [hw1 * a + hw * b for a, b in zip(*y)]
            v = [hh * a for a in z[0]], [hh1 * a + hh * b for a, b in zip(*z)]
            ### The moments of the cross-section, of one shape or of a blend at each node
            around = [np.known_value(shapes[j]) for j in (i, i + 1)]
            if all(a is not None for a in around) and all(a == around[0] for a in around):
                m = [0 * nodes + f for f in outline_moments(float(around[0]))]
            else:
                m = outline_moments(limited_curve(h2, bends, i, nodes, shapes))
            return section_integrals((o[0], o[1]), u, v, m, node_weights)

        return {int(i): integrals(int(i)) for i in onp.flatnonzero(curved)}

    def _compute_frames(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the local frames of all cross-sections, without a jump from one to the next.

        They are those of `FuselageXSec.compute_frame()`, but that one jumps by 180 degrees about the x-axis where a
        body turns past vertical. Such frames are turned back here; see `_without_jumps()`.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            The axes (xg_local, yg_local, zg_local), each with a row for each cross-section.
        """
        return _without_jumps(*self._stack_xsecs().compute_frame())

    def _get_outlines(self, theta: np.ndarray) -> list[np.ndarray]:
        """Get points on the perimeters of all cross-sections, as Nx3 arrays; see `FuselageXSec.get_3D_coordinates()`."""
        xg, yg, zg = self._compute_frames()
        return [
            np.stack(
                xsec.get_3D_coordinates(theta, _frame=(xg[i], yg[i], zg[i])), axis=1
            )
            for i, xsec in enumerate(self.xsecs)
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
            "Fuselage._compute_frame_of_FuselageXSec() is deprecated, and works until version 6. "
            "Use FuselageXSec.compute_frame() instead.",
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )

        return self.xsecs[index].compute_frame()


def _limited_pair(loft_curve: tuple, i: int, shapes) -> list:
    """The limited tangents of the shapes at both ends of section i (`_loft.limited_curve()`), as arrays."""
    from aerosandbox.geometry._loft import limited_tangents

    h2, curved = loft_curve
    pair = [x for x, _ in limited_tangents(h2, curved, i, lambda j: shapes[j])]
    return [np.array(x, float) if onp.isscalar(x) else x for x in pair]


def _without_jumps(
    xg: np.ndarray, yg: np.ndarray, zg: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Turn frames (each axis with a row for each cross-section) by 180 degrees about their x-axes where they differ from
    the frame before by more than 90 degrees. (If two x-axes are opposite, there is no answer, and nothing is turned.)
    """
    alignments = np.sum(yg[:-1] * yg[1:] + zg[:-1] * zg[1:], axis=1)
    jumps = np.where(alignments < -1e-9, 1, 0)
    signs = 1 - 2 * np.mod(np.cumsum(jumps), 2)
    signs = np.concatenate([np.ones(1), signs])[:, None]
    return xg, signs * yg, signs * zg


def _superellipse(c, shape):
    """A coordinate of a point of a superellipse of unit size, from the cosine or sine of its angle."""
    return np.abs(c) ** (2 / shape) * np.where(c > 0, 1, -1)


def _outline(terms: tuple | list, cosines, sines) -> tuple:
    """
    The coordinates y and z of an outline, along its width and its height, at these cosines and sines of the angle (see
    `FuselageXSec.get_3D_coordinates()`), from its `FuselageXSec._terms()`: the sum of its superellipses' points.
    """
    y = z = None
    for shape, width, height in zip(*terms):
        y_k, z_k = width / 2 * _superellipse(cosines, shape), height / 2 * _superellipse(sines, shape)
        y, z = (y_k, z_k) if y is None else (y + y_k, z + z_k)
    return y, z


def _is_point(xsec: "FuselageXSec") -> bool:
    """Whether a cross-section is known to be a point: of a width and a height that are numbers (or arrays of NumPy),
    and zero."""
    for x in (xsec.width, xsec.height):
        if not (x == 0 if isinstance(x, (int, float)) else isinstance(x, (onp.number, onp.ndarray)) and not onp.any(x)):
            return False
    return True


def _perimeter_fit(width, height, shape):
    """The fit of the perimeter of a superellipse (see `FuselageXSec.xsec_perimeter()`), of numbers or arrays."""
    size = np.maximum(width, height)
    w, h = ((x + 1e-16) / (size + 1e-16) for x in (width, height))  # As `FuselageXSec._size_and_proportions()`
    return size * (w + h) * _perimeter_shape_factor(w, h, shape)


def _perimeter_shape_factor(width, height, shape):
    """The ratio of the perimeter to `width + height`, of the proportions of `FuselageXSec._size_and_proportions()`."""
    h = ((width - height) / (width + height)) ** 2
    u = 1 / shape
    # How much a section with equal width and height lacks of a square's
    corners = (
        u
        * (1.11199 + u * (3.61966 - 2.3236 * u))
        / (1 + u * (3.79503 - 0.68424 * u))
    )
    p = -0.63933 + u * (1.66563 + u * (-3.56338 + 2.94016 * u))
    q = -0.88516 + u * (1.52374 + u * (-2.30958 + 2.30421 * u))
    return 2 - corners * (1 - h) * (1 + h * p) / (1 + h * q)


def _known_same(a, b) -> Any:
    """
    Whether two shapes are known to be one (elementwise, for arrays): numbers that are equal, or unknowns of an `Opti` of
    one formula; not tensors of the same value, which have derivatives of their own.
    """
    if a is b:
        return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):  # (Of NumPy's too)
        return a == b
    if np.is_number(a) and np.is_number(b):
        return onp.asarray(a) == onp.asarray(b)
    if np.library_of(a) == "unsolved" or np.library_of(b) == "unsolved":
        known = np.known_value(b - a)
        return False if known is None else onp.asarray(known) == 0
    return False


def _corner_shape(shape_a, shape_b, width_a, width_b, height_a, height_b, s):
    """
    The shape of the superellipse through the corners of the straight surface's outline at the fraction `s` of the way
    from a cross-section of `shape_a`, `width_a` and `height_a` to one of `shape_b` (see
    `Fuselage.subdivide_sections()`): each corner is at 2^(-1/shape) of the half width and height, and each end counts
    in proportion to its size.
    """
    width = width_a * (1 - s) + width_b * s
    height = height_a * (1 - s) + height_b * s
    b_share = (share(width_b * s, width, s) + share(height_b * s, height, s)) / 2  # (Two sizes of zero: as if equal)
    corner_ratio = 2 ** (1 / shape_a - 1 / shape_b)
    return 1 / (1 / shape_a - np.log(1 + b_share * (corner_ratio - 1)) / np.log(2))


def _perimeters(xsecs: "FuselageXSec") -> tuple:
    """
    The perimeters of the stacked cross-sections `xsecs` (of `Fuselage._stack_xsecs()`), and for each section between
    them, the perimeter of the straight surface's outline halfway, as `FuselageXSec.xsec_perimeter()` gives that of a
    piece there: the fit of the superellipse through its corners (`_corner_shape()`), times the ratio of the lengths
    (`perimeter_ratio()`) where the shapes are not known to be one. (Of superellipses of one shape, one fit for all.) And
    whether both ends of each section are known to be superellipses of one shape and the same proportions: the fit is
    homogeneous, so there the perimeter halfway is the mean of the ends', and Simpson's rule the trapezoidal one (the
    perimeters halfway are None if all are so).
    """
    widths, heights, shapes = xsecs.width, xsecs.height, xsecs.shape
    n = np.length(widths)
    width, height = (widths[:-1] + widths[1:]) / 2, (heights[:-1] + heights[1:]) / 2
    if xsecs._blend is None and all(type(x) is onp.ndarray for x in (widths, heights, shapes)):  # (Quickly, of numbers)
        same = shapes[:-1] == shapes[1:]
        similar = same & (widths[:-1] * heights[1:] == widths[1:] * heights[:-1])
    else:
        same = onp.zeros(n - 1, bool) | (xsecs._blend is None and _known_same(shapes[:-1], shapes[1:]))
        similar = same & _known_same(widths[:-1] * heights[1:], widths[1:] * heights[:-1])
    if similar.all():  # The fit is homogeneous: halfway, the mean of the ends'
        return xsecs.xsec_perimeter(), None, similar
    if same.all():  # Superellipses of one shape: one fit for all
        both = _perimeter_fit(
            *(np.concatenate([x, y]) for x, y in ((widths, width), (heights, height), (shapes, shapes[:-1])))
        )
        return both[:n], both[n:], similar
    corner = _corner_shape(shapes[:-1], shapes[1:], widths[:-1], widths[1:], heights[:-1], heights[1:], 0.5)
    shape = np.where(same, shapes[:-1], corner)
    fit = _perimeter_fit(width, height, shape)
    terms = [[x[k] for x in t for k in (slice(None, -1), slice(1, None))] for t in xsecs._terms()]
    ratio = perimeter_ratio(terms[0], [w / 2 for w in terms[1]], [h / 2 for h in terms[2]], shape, width, height)
    return xsecs.xsec_perimeter(), fit * np.where(same, 1.0, ratio), similar


def _mixed_areas(xsecs: "FuselageXSec") -> tuple:
    """
    For each section between the stacked cross-sections `xsecs` (of `Fuselage._stack_xsecs()`), the mixed terms of its
    area vector (see `Fuselage.volume()`): of the width of the first and the height of the second, and of the width of
    the second and the height of the first, each times their mixed factor: for superellipses, `mixed_area_factor()`
    of their shapes, and of blends, the sum of such terms for each pair of their superellipses
    (`_superellipse.blend_area()`).
    """
    widths, heights = xsecs.width, xsecs.height
    if xsecs._blend is None:
        shapes = xsecs.shape * np.ones(np.length(widths))
        factor = mixed_area_factor(shapes[:-1], shapes[1:])
        return factor * widths[:-1] * heights[1:], factor * widths[1:] * heights[:-1]
    shapes, y, z = xsecs._terms()

    def mixed(a: slice, b: slice):
        return blend_area([(s[a], w[a]) for s, w in zip(shapes, y)], [(s[b], h[b]) for s, h in zip(shapes, z)])

    return mixed(slice(None, -1), slice(1, None)), mixed(slice(1, None), slice(None, -1))


def _blend_plan(xsec_a: "FuselageXSec", xsec_b: "FuselageXSec", points: Sequence[bool]) -> tuple | None:
    """
    For the cross-sections between `xsec_a` and `xsec_b` on the straight surface (see `Fuselage.subdivide_sections()`),
    of which `points` says whether each is a point (`_is_point()`):
    the two superellipses that it blends, and the width and height of the second of them in each of the two
    cross-sections, as (shape, shape, (width a, height a), (width b, height b)). None if it is one superellipse: of a
    shape that both have, or of one of them where the other is a point (whose shape is no part of the surface); a
    `ValueError` if it would blend more than two.
    """

    shapes: list = []
    sizes = []  # Of each cross-section: the width and the height of each of its superellipses
    for xsec, point in zip((xsec_a, xsec_b), points):
        own = {}
        for shape, width, height in zip(*xsec._terms()) if not point else ():
            i = next((i for i, s in enumerate(shapes) if onp.all(_known_same(s, shape))), len(shapes))
            if i == len(shapes):
                shapes.append(shape)
            w, h = own.get(i, (0.0, 0.0))
            own[i] = (w + width, h + height)
        sizes.append(own)
    if len(shapes) <= 1:
        return None
    if len(shapes) > 2:
        raise ValueError(
            "Between these two cross-sections of a fuselage, the straight surface blends three or more superellipses, "
            "which a `FuselageXSec` can't hold: one of them is a blend of two shapes, from `subdivide_sections()` of "
            "other cross-sections. Set the `shape` of it, which makes it a superellipse, or subdivide the fuselage "
            "that it came from."
        )
    return shapes[0], shapes[1], *(own.get(1, (0.0, 0.0)) for own in sizes)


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
        The direction of the x-axis, in geometry axes. Does not need to be a unit vector. For several frames, an array
        with a row for each.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        A tuple of (xg_local, yg_local, zg_local), in geometry axes.
    """
    xg_local = xyz_normal / np.linalg.norm(xyz_normal, axis=-1, keepdims=True)
    x, y = xg_local[..., 0], xg_local[..., 1]

    horizontal_norm_squared = x**2 + y**2
    is_vertical = horizontal_norm_squared < 1e-20
    horizontal_norm = np.where(is_vertical, 1, horizontal_norm_squared) ** 0.5
    yg_local = np.stack(
        [
            np.where(is_vertical, 0, -y / horizontal_norm),
            np.where(is_vertical, 1, x / horizontal_norm),
            0 * x,
        ],
        axis=-1,
    )

    return xg_local, yg_local, np.cross(xg_local, yg_local)


class FuselageXSec(AeroSandboxObject):
    """
    A cross-section ("X-section") of a fuselage: its position, size and shape.
    """

    width: Scalar
    height: Scalar

    def __init__(
        self,
        xyz_c: ArrayLike | None = None,
        xyz_normal: ArrayLike | None = None,
        radius: Scalar | None = None,
        width: Scalar | None = None,
        height: Scalar | None = None,
        shape: Scalar = 2.0,
        analysis_specific_options: dict[type | str, dict[str, Any]] | None = None,
        *,
        xyz_up: np.ndarray | Sequence[float] | None = None,
        crease: bool = False,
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
        xyz_c : ArrayLike | None
            An array-like that represents the xyz-coordinates of the center of this fuselage
            cross-section, in geometry axes.
        xyz_normal : ArrayLike | None
            An array-like that represents the xyz-coordinates of the normal vector of this
            fuselage cross-section, in geometry axes.
        radius : Scalar | None
            Radius of the fuselage cross-section.
        width : Scalar | None
            Width of the fuselage cross-section.
        height : Scalar | None
            Height of the fuselage cross-section.
        shape : Scalar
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

            This is more easily demonstrated / understood with an example:

            >>> analysis_specific_options = {
            >>>     "MyAnalysis": dict(
            >>>         my_option=1,
            >>>     )
            >>> }
        xyz_up : np.ndarray | Sequence[float] | None
            The direction of the cross-section's `height`, in geometry axes; it need not be normal to `xyz_normal`
            (only its part across the normal counts). None (the default): as close to the z-axis as the normal lets it
            be, with the `width` horizontal. A fuselage turned by a frame gets one, so that a cross-section of any
            outline turns with it: a nacelle on a wing with dihedral.
        crease : bool
            Whether the surface of a smooth loft (`Fuselage(loft="smooth")`) has a crease here: the intervals next to
            this cross-section are straight, and the curves beyond meet them tangentially. In a straight loft, every
            cross-section is a crease.
        """
        ### Set defaults
        if xyz_c is None:
            xyz_c = np.array([0.0, 0.0, 0.0])
        if xyz_normal is None:
            xyz_normal = np.array([1.0, 0.0, 0.0])  # points backwards
        if analysis_specific_options is None:
            analysis_specific_options = {}

        ### Set width and height
        if radius is not None:
            if width is not None or height is not None:
                raise ValueError(
                    "Cannot specify both `radius` and (`width`, `height`) parameters - must be one or the other."
                )

            self.width = 2 * radius
            self.height = 2 * radius

        else:
            if width is None or height is None:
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
        self.xyz_up = None if xyz_up is None else np.array(xyz_up)
        self.crease = crease

    xyz_up = None  # Objects from old files don't have these
    crease = False
    # Of a cross-section that `Fuselage.subdivide_sections()` makes between two of different shapes, on the straight
    # surface between them: (shape a, shape b, width b, height b), for the outline y = ((width - width b) c_a + width b
    # c_b) / 2, z = ((height - height b) e_a + height b e_b) / 2 (linear in the sizes), where c and e are the
    # superellipse's cos^(2/shape) and sin^(2/shape) of the angle (see `get_3D_coordinates()`). Its `shape` is then the
    # superellipse through the corners of that outline, which OpenVSP files get; setting `shape` makes it that
    # superellipse, and editing the width or the height scales the size of each part (see `_FuselageXSecOfLoft`).
    # None for a superellipse.
    _blend: tuple | None = None

    def __repr__(self) -> str:
        shape = self.shape if self._blend is None else f"blend of {self._blend[0]} and {self._blend[1]}"
        return f"FuselageXSec (xyz_c: {self.xyz_c}, width: {self.width}, height: {self.height}, shape: {shape})"

    def _terms(self) -> tuple[list, list, list]:
        """The superellipses whose points the outline sums (one, or two for a blend; see `_blend`): their shapes, widths
        and heights."""
        if self._blend is None:
            return [self.shape], [self.width], [self.height]
        a, b, width, height = self._blend
        return [a, b], [self.width - width, width], [self.height - height, height]

    def xsec_area(self):
        """
        Compute the FuselageXSec's cross-sectional (xsec) area.

        The area of a superellipse with shape parameter `s` is, exactly:

            area = width * height * (gamma(1 + 1/s))^2 / gamma(1 + 2/s)

        where gamma() is the gamma function: 1/2 of the box around it for s = 1 (a diamond), pi/4 for s = 2 (an
        ellipse), and all of it for s = inf (a box). CasADi has no gamma function, so this one is Lanczos's
        approximation (see `aerosandbox.geometry._superellipse.log_gamma()`), to rounding, in every array library and
        for unknowns of an `Opti`; it is smooth in `s` for all s > 0. (Through 4.x, it was a fit, within 0.02%.)

        Returns
        -------
        Scalar
            The cross-sectional area of the FuselageXSec.
        """
        if self._blend is not None:  # The sum of the mixed terms of its superellipses
            shapes, widths, heights = self._terms()
            return blend_area(list(zip(shapes, widths)), list(zip(shapes, heights)))
        return self.width * self.height * self._area_shape_factor()

    def _size_and_proportions(self):
        """
        Return the larger one of the width and the height, and both of them divided by it.

        Formulas with these are smooth where a fuselage begins or ends in a point. There, the root of a square is not.
        """
        size = np.maximum(self.width, self.height)
        return size, *((x + 1e-16) / (size + 1e-16) for x in (self.width, self.height))

    def _area_shape_factor(self):
        """
        Return the ratio of the cross-sectional area to `width * height`; see `xsec_area()`. Of a blend of superellipses
        (see `_blend`), that of its outline, exactly (and of its `shape` where it has no area).
        """
        if self._blend is not None:
            return share(self.xsec_area(), self.width * self.height, area_factor(self.shape))
        return area_factor(self.shape)

    def xsec_perimeter(self):
        """
        Compute the FuselageXSec's perimeter.

        ("Circumference" in the case of a circular cross-section.)

        The perimeter of a superellipse has no closed form. This is a fit of the exact one (within 0.09%, and 0.013% for
        ellipses), of the form that Ramanujan found for ellipses: with h = ((width - height) / (width + height))^2,

            perimeter = (width + height) * (2 - c(s) * (1 - h) * (1 + h p(s)) / (1 + h q(s))),

        where s is the shape parameter, and c, p and q are rational functions of 1 / s. It is exact for a square (s =
        Inf) and for a line (h = 1), and within 0.02% where the width and the height are equal. As a function of h, which
        is smooth in the width and the height, it is smooth also where they are equal, as a fit to the larger of the two
        divided by the smaller would not be. `AeroSandbox/studies/SuperellipseProperties/perimeter_smooth_fit.py` makes
        the fit. Of a cross-section that `Fuselage.subdivide_sections()` makes between two shapes, whose outline blends
        their superellipses, this fit of its `shape` (the superellipse through the corners of the outline) times the
        ratio of the two outlines' lengths, by quadrature (within 1e-8 each; see `_superellipse.perimeter_ratio()`): so
        within the fit's error of the exact length, and the fit's value itself where the two shapes are equal, whether
        they are known to be one (numbers) or not (two tensors, or unknowns of an `Opti`, whose pieces are blends).

        Returns
        -------
        Scalar
            The perimeter of the FuselageXSec.
        """
        fit = _perimeter_fit(self.width, self.height, self.shape)
        if self._blend is None:
            return fit
        return fit * perimeter_ratio(*self._terms(), self.shape, self.width, self.height)

    def _area_over_perimeter(self):
        """Return the ratio of the area to the perimeter, also for a point, where both are zero."""
        if self._blend is not None:
            return share(self.xsec_area(), self.xsec_perimeter(), 0.0)
        size, width, height = self._size_and_proportions()
        return (
            size
            * width
            * height
            * self._area_shape_factor()
            / ((width + height) * _perimeter_shape_factor(width, height, self.shape))
        )

    def compute_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the local coordinate frame of the FuselageXSec, in aircraft geometry axes.

        xg_local is aligned with the FuselageXSec's normal vector.

        zg_local is `xyz_up`, or else the z-axis of the aircraft geometry axes, projected onto the
        FuselageXSec's plane. (Without `xyz_up`, if the normal vector is vertical, yg_local is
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
        if self.xyz_up is None:
            return _compute_frame_from_normal(self.xyz_normal)
        xg_local = self.xyz_normal / np.linalg.norm(
            self.xyz_normal, axis=-1, keepdims=True
        )
        zg_local = (
            self.xyz_up
            - np.sum(self.xyz_up * xg_local, axis=-1, keepdims=True) * xg_local
        )
        zg_local = zg_local / np.linalg.norm(zg_local, axis=-1, keepdims=True)
        return xg_local, np.cross(zg_local, xg_local), zg_local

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

        y, z = _outline(self._terms(), ct, st)

        _, yg_local, zg_local = self.compute_frame() if _frame is None else _frame

        return (
            self.xyz_c[0] + y * yg_local[0] + z * zg_local[0],
            self.xyz_c[1] + y * yg_local[1] + z * zg_local[1],
            self.xyz_c[2] + y * yg_local[2] + z * zg_local[2],
        )

    def equivalent_radius(
        self, preserve: Literal["area", "perimeter"] = "area"
    ) -> Scalar:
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
            size, width, height = self._size_and_proportions()
            return size * (width * height * self._area_shape_factor() / np.pi) ** 0.5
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
        new_xsec = self.copy()
        new_xsec.xyz_c = new_xsec.xyz_c + np.array(xyz)
        return new_xsec


class _FuselageXSecOfLoft(FuselageXSec):
    """
    A cross-section that `Fuselage.subdivide_sections()` makes on the straight surface between two of different shapes:
    its outline blends their superellipses (see `FuselageXSec._blend`). Setting its `shape` makes it that superellipse.
    """

    _private_data = ("_blend",)  # What files hold of these; see `AeroSandboxObject`

    def __setattr__(self, name: str, value: Any) -> None:
        blend = self.__dict__.get("_blend") if name in ("width", "height") and name in self.__dict__ else None
        if blend is not None:  # An edit: each part keeps its share
            k, other = (2, "height") if name == "width" else (3, "width")
            old, size = getattr(self, name), blend[k]
            # (Of a size of zero, no surface says how it divides: as the other size does, or in halves)
            limit = share(blend[5 - k], getattr(self, other), 0.5)
            blend = list(blend)
            blend[k] = value * share(size, old, limit)
            self.__dict__["_blend"] = tuple(blend)
        super().__setattr__(name, value)
        if name == "shape":  # A shape of its own: a superellipse
            self.__dict__.pop("_blend", None)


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
