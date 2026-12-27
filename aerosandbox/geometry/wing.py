from aerosandbox import _version5
from aerosandbox._renamed import renamed_arguments
from aerosandbox.common import (
    AeroSandboxObject,
    _unexpected_arguments_error,
    _warn_about_unexpected_arguments,
)
from itertools import pairwise
from typing import Any, Callable, Literal, Sequence
from aerosandbox.geometry.airfoil import Airfoil, KulfanAirfoil
from numpy import pi
import casadi as cas
import aerosandbox.numpy as np
from aerosandbox.numpy._determine_type import _is_symbolic
import aerosandbox.geometry.mesh_utilities as mesh_utils
import copy
import weakref
from aerosandbox.numpy.typing import ArrayLike, Scalar
from aerosandbox.weights.mass_properties import MassProperties
from aerosandbox.weights.mass_properties_of_shapes import _mass_properties_of_loft

# The wings that have warned that they are upside down here, see `Wing._warn_if_upside_down()`: id(wing): wing. A wing
# drops out when it is freed, as the copies that `Trim` makes at each step are.
_warned_upside_down = weakref.WeakValueDictionary()


class Wing(AeroSandboxObject):
    """
    A wing, a tail or a fin, given by its cross-sections.

    A wing consists chiefly of a collection of cross-sections, or "xsecs". A cross-section
    is a 2D "slice" of a wing. These can be accessed with `Wing.xsecs`, which gives a list
    of xsecs in the Wing. Each xsec is a WingXSec object, a class that is defined
    separately.

    You may also see references to wing "sections", which are different than
    cross-sections (xsecs)! Sections are the portions of the wing that are in between
    xsecs. In other words, a wing with N cross-sections (xsecs, WingXSec objects) will
    always have N-1 sections. Sections are never explicitly defined, since you can get all
    needed information by lofting from the adjacent cross-sections. For example, section 0
    (the first one) is a loft between cross-sections 0 and 1.

    Wings are lofted linearly between cross-sections.

    If the wing is symmetric across the XZ plane, just define the right half and supply
    `symmetric=True` in the constructor.

    If the wing is not symmetric across the XZ plane (e.g., a single vertical stabilizer),
    just define the wing.

    The upper side of the airfoils follows from the direction in which the cross-sections are given: it is up if they run
    from left to right (towards +y), such as from the root to the right tip. If they run upwards (as in a fin), it is on
    the left, and if they run back towards the root (as on the upper wing of a box wing), it is on the bottom.
    """

    def __init__(
        self,
        name: str | None = None,
        xsecs: list["WingXSec"] | None = None,
        symmetric: bool = False,
        color: (str | tuple[float]) | None = None,
        analysis_specific_options: dict[type, dict[str, Any]] | None = None,
        **kwargs,  # Only to allow for capturing of deprecated arguments, don't use this.
    ):
        """
        Define a new wing object.

        Parameters
        ----------
        name : str | None
            Name of the wing [optional]. It can help when debugging to give each wing a
            sensible name.
        xsecs : list["WingXSec"] | None
            A list of wing cross-sections ("xsecs") in the form of WingXSec objects.
        symmetric : bool
            Is the wing symmetric across the XZ plane?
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
            >>>     asb.AVL: dict(
            >>>         chordwise_resolution=20,
            >>>     )
            >>> }
        """
        ### Set defaults
        if name is None:
            name = "Untitled"
        if xsecs is None:
            xsecs: list["WingXSec"] = []
        if analysis_specific_options is None:
            analysis_specific_options = {}

        ### Initialize
        self.name = name
        self.xsecs = xsecs
        self.symmetric = symmetric
        self.color = color
        self.analysis_specific_options = analysis_specific_options

        ### Handle deprecated parameters
        if "xyz_le" in kwargs:
            import warnings

            warnings.warn(
                "The `xyz_le` input for Wing is pending deprecation and will be removed in a future version. Use Wing().translate(xyz) instead.",
                stacklevel=2,
            )
            xyz_le = kwargs.pop("xyz_le")
            self.xsecs = [xsec.translate(xyz_le) for xsec in self.xsecs]

        if kwargs:
            _warn_about_unexpected_arguments(Wing, kwargs)

        if self.xsecs:
            *others, last = self.xsecs
            names = {surf.name for xsec in others for surf in xsec.control_surfaces}
            without_effect = {s.name for s in last.control_surfaces} - names
            if without_effect:
                import warnings

                warnings.warn(
                    f"Control surfaces extend from their cross-section to the next one. So, these have no effect, since only "
                    f"the last cross-section of the wing '{name}' has them: {sorted(without_effect)}.",
                    stacklevel=2,
                )

    def __repr__(self) -> str:
        n_xsecs = len(self.xsecs)
        symmetry_description = "symmetric" if self.symmetric else "asymmetric"
        return f"Wing '{self.name}' ({len(self.xsecs)} {'xsec' if n_xsecs == 1 else 'xsecs'}, {symmetry_description})"

    def translate(self, xyz: np.ndarray | Sequence[float]) -> "Wing":
        """
        Translate the entire Wing by a certain amount.

        Parameters
        ----------
        xyz : np.ndarray | Sequence[float]
            The amount to translate the Wing. Given as a 3-element vector.

        Returns
        -------
        Wing
            The new wing object.
        """
        new_wing = copy.copy(self)
        new_wing.xsecs = [xsec.translate(xyz) for xsec in new_wing.xsecs]
        return new_wing

    @renamed_arguments
    def deform(
        self,
        displacements: Sequence[ArrayLike] = (0, 0, 0),
        *,
        twist_deg: ArrayLike = 0.0,
        axis_x_over_c: float = 0.25,
    ) -> "Wing":
        """
        Move and twist the cross-sections of the wing, for example to the shape that it has in flight.

        Each cross-section moves with the point where an axis along the wing crosses its chord, and
        twists about this point. For a flexible wing, use the elastic axis.

        If the wing has few cross-sections, use `Wing.subdivide_sections()` first, since it is
        straight between them.

        Parameters
        ----------
        displacements : Sequence[ArrayLike]
            How far the points on the axis move, as a list of the [x, y, z] components in geometry axes
            [m]. So the third is the heave, and the first bends the wing aft. Each is a single value, or
            an array with one value for each cross-section. (For an array of points, with one row for
            each cross-section, pass its transpose.)
        twist_deg : ArrayLike
            The twist that is added to that of the cross-sections, positive nose-up [degrees]. A single
            value, or an array with one value for each cross-section. As in `WingXSec`, it turns the
            wing about an axis from the first to the last cross-section. So on a wing that runs to the
            left, positive is nose-down.
        axis_x_over_c : float
            Where along the chord the axis is, as a fraction of the chord.

        Returns
        -------
        Wing
            The deformed wing, as a new object.

        Examples
        --------
        Bend the tip up by 0.5 m, and twist it nose-down by 2 degrees:

        >>> wing = wing.subdivide_sections(10)
        >>> y_over_b = np.linspace(0, 1, len(wing.xsecs))
        >>> wing.deform([0, 0, 0.5 * y_over_b**2], twist_deg=-2 * y_over_b, axis_x_over_c=0.35)
        """
        n = len(self.xsecs)

        def at_xsecs(x, name):
            if np.length(x) not in (1, n):
                raise ValueError(
                    f"`{name}` must have one value for each of the wing's {n} cross-sections, or be a "
                    f"single value, but it has {np.length(x)}."
                )
            return x * np.ones(n)

        displacements = [at_xsecs(x, "displacements") for x in displacements]
        twist_deg = at_xsecs(twist_deg, "twist_deg")

        ### Find the vectors from the axis to the leading edge, before and after
        # The direction of each chord line follows from the twist and from the dihedral of the axis.
        def get_vectors_to_leading_edge(points, twist):
            axis = copy.copy(self)
            axis.xsecs = [copy.copy(xsec) for xsec in self.xsecs]
            for i, xsec in enumerate(axis.xsecs):
                xsec.xyz_le = points[i]
                xsec.twist_deg = xsec.twist_deg + twist[i]
            return [
                axis._compute_xyz_of_WingXSec(i, -axis_x_over_c, 0) - points[i]
                for i in range(n)
            ]

        displacements = [np.array([x[i] for x in displacements]) for i in range(n)]
        points = [self._compute_xyz_of_WingXSec(i, axis_x_over_c, 0) for i in range(n)]
        before = get_vectors_to_leading_edge(points, np.zeros(n))
        after = get_vectors_to_leading_edge(
            [point + d for point, d in zip(points, displacements)], twist_deg
        )

        new_wing = self.translate([0, 0, 0])  # Copies the control surfaces, too
        for i, xsec in enumerate(new_wing.xsecs):
            xsec.xyz_le = xsec.xyz_le + displacements[i] + after[i] - before[i]
            xsec.twist_deg = xsec.twist_deg + twist_deg[i]
        return new_wing

    def span(
        self,
        type: Literal[
            "xyz", "xy", "top", "yz", "front", "xz", "side", "x", "y", "z"
        ] = "yz",
        include_centerline_distance=False,
        _sectional: bool = False,
    ) -> float | list[float]:
        """
        Compute the span, with options for various ways of measuring this (see `type` argument).

        If the wing is symmetric, both left/right sides are included in order to obtain the full
        span. In the case where the root cross-section is not coincident with the center plane
        (e.g., XZ plane), this function's behavior depends on the `include_centerline_distance`
        argument.

        Parameters
        ----------
        type : Literal["xyz", "xy", "top", "yz", "front", "xz", "side", "x", "y", "z"]
            One of the following options, as a string:

            * "xyz": First, computes the quarter-chord point of each WingXSec. Then, connects
              these with straight lines. Then, adds up the lengths of these lines.

            * "xy" or "top": Same as "xyz", except it projects each line segment onto the XY
              plane before adding up the lengths.

            * "yz" (default) or "front": Same as "xyz", except it projects each line segment
              onto the YZ plane (i.e., front view) before adding up the lengths.

            * "xz" or "side": Same as "xyz", except it projects each line segment onto the XZ
              plane before adding up the lengths. Rarely needed.

            * "x": Same as "xyz", except it only counts the x-components of each line segment
              (in absolute value) when adding up the lengths.

            * "y": Same as "xyz", except it only counts the y-components of each line segment
              (in absolute value) when adding up the lengths.

            * "z": Same as "xyz", except it only counts the z-components of each line segment
              (in absolute value) when adding up the lengths.
        include_centerline_distance : bool
            A boolean flag that tells the function what to do if the root of a symmetric wing
            is not coincident with the centerline plane (i.e., XZ plane). Has no effect if the
            wing is not symmetric, as it then has no fictitious center.

            * If True, we first figure out which WingXSec has its quarter-chord point closest
              to the centerline plane (i.e., XZ plane). Then, we compute the distance from that
              quarter-chord point directly to the centerline plane (along Y). We then add that
              distance to the span calculation. In other words, the fictitious span connecting
              the left and right root cross-sections is included.

            * If False, this distance is ignored. In other words, the fictitious span
              connecting the left and right root cross-sections is not included. This is the
              default behavior.

            Note: For computation, either the root WingXSec (i.e., index=0) or the tip WingXSec
            (i.e., index=-1) is used, whichever is closer to the centerline plane. This will
            almost-always be the root WingXSec, but some weird edge cases (e.g., a half-wing
            defined on the left-hand-side of the airplane, rather than the conventional
            right-hand side) will result in the tip WingXSec being used.
        _sectional : bool
            A boolean. If False, returns the total span. If True, returns a list of spans for
            each of the `n-1` lofted sections (between the `n` wing cross-sections in
            wing.xsec).

        Returns
        -------
        float | list[float]
            The span. If `_sectional` is True, returns a list of sectional spans instead.
        """
        # Check inputs
        if include_centerline_distance and _sectional:
            raise ValueError(
                "Cannot use `_sectional` with `include_centerline_distance`!"
            )

        # Handle overloaded names
        if type == "top":
            type = "xy"
        elif type == "front":
            type = "yz"
        elif type == "side":
            type = "xz"

        # Figure out where the quarter-chord points of each WingXSec are
        i_range = range(len(self.xsecs))

        quarter_chord_locations = [
            self._compute_xyz_of_WingXSec(
                i,
                x_nondim=0.25,
                z_nondim=0,
            )
            for i in i_range
        ]

        # Compute sectional spans. (1e-100 keeps the gradient finite for a step, whose span is zero.)
        sectional_spans = []

        for inner_i, outer_i in zip(i_range, i_range[1:]):
            quarter_chord_vector = (
                quarter_chord_locations[outer_i] - quarter_chord_locations[inner_i]
            )

            if type == "xyz":
                section_span = (
                    quarter_chord_vector[0] ** 2
                    + quarter_chord_vector[1] ** 2
                    + quarter_chord_vector[2] ** 2
                    + 1e-100
                ) ** 0.5

            elif type == "xy":
                section_span = (
                    quarter_chord_vector[0] ** 2 + quarter_chord_vector[1] ** 2 + 1e-100
                ) ** 0.5

            elif type == "yz":
                section_span = (
                    quarter_chord_vector[1] ** 2 + quarter_chord_vector[2] ** 2 + 1e-100
                ) ** 0.5

            elif type == "xz":
                section_span = (
                    quarter_chord_vector[0] ** 2 + quarter_chord_vector[2] ** 2 + 1e-100
                ) ** 0.5

            elif type == "x":
                section_span = np.abs(quarter_chord_vector[0])

            elif type == "y":
                section_span = np.abs(quarter_chord_vector[1])

            elif type == "z":
                section_span = np.abs(quarter_chord_vector[2])

            else:
                raise ValueError("Bad value of 'type'!")

            sectional_spans.append(section_span)

        if _sectional:
            return sectional_spans

        half_span = sum(sectional_spans)

        if include_centerline_distance and self.symmetric and len(self.xsecs) > 0:
            half_span_to_XZ_plane = np.inf

            for i in i_range:
                half_span_to_XZ_plane = np.minimum(
                    half_span_to_XZ_plane, np.abs(quarter_chord_locations[i][1])
                )

            half_span = half_span + half_span_to_XZ_plane

        if self.symmetric:
            span = 2 * half_span
        else:
            span = half_span

        return span

    def area(
        self,
        type: Literal[
            "planform", "wetted", "xy", "projected", "top", "xz", "side", "yz"
        ] = "planform",
        include_centerline_distance=False,
        _sectional: bool = False,
    ) -> float | list[float]:
        """
        Compute the wing area, with options for various measurement methods (see `type` argument).

        If the wing is symmetric, both left/right sides are included in order to obtain the full
        area. In the case where the root cross-section is not coincident with the center plane
        (e.g., XZ plane), this function's behavior depends on the `include_centerline_distance`
        argument.

        Parameters
        ----------
        type : Literal["planform", "wetted", "xy", "projected", "top", "xz", "side", "yz"]
            One of the following options, as a string:

            * "planform" (default): First, lofts a quadrilateral mean camber surface between
              each WingXSec. Then, computes the area of each of these sectional surfaces. Then,
              sums up all the areas and returns it. When airplane designers refer to "wing
              area" (in the absence of any other qualifiers), this is typically what they mean.

            * "wetted": Computes the actual surface area of the wing that is in contact with
              the air. Will typically be a little more than double the "planform" area above;
              intuitively, this is because it adds both the "top" and "bottom" surface areas.
              Accounts for airfoil thickness/shape effects.

            * "xy" or "projected" or "top": Same as "planform", but each sectional surface is
              projected onto the XY plane (i.e., top-down view) before computing the areas.
              Note that if you try to use this method with a vertically-oriented wing, like
              most vertical stabilizers, you will get an area near zero.

            * "xz" or "side": Same as "planform", but each sectional surface is projected onto
              the XZ plane before computing the areas.
        include_centerline_distance : bool
            A boolean flag that tells the function what to do if the root chord of a symmetric
            wing is not coincident with the centerline plane (i.e., XZ plane). Has no effect if
            the wing is not symmetric, as it then has no fictitious center.

            * If True, we first figure out which WingXSec is closest to the centerline plane
              (i.e., XZ plane). Then, we imagine that this WingXSec is extruded along the Y
              axis to the centerline plane (assuming a straight extrusion to produce a
              rectangular mid-camber surface). In doing so, we use the wing geometric chord as
              the extrusion width. We then add the area of this fictitious surface to the area
              calculation.

            * If False, this function will simply ignore this fictitious wing area. This is
              the default behavior.
        _sectional : bool
            A boolean. If False, returns the total area. If True, returns a list of areas for
            each of the `n-1` lofted sections (between the `n` wing cross-sections in
            wing.xsec).

        Returns
        -------
        float | list[float]
            The wing area. If `_sectional` is True, returns a list of sectional areas instead.
        """
        # Check inputs
        if include_centerline_distance and _sectional:
            raise ValueError(
                "`include_centerline_distance` and `_sectional` cannot both be True!"
            )

        # Handle overloaded names
        if type == "projected" or type == "top":
            type = "xy"

        elif type == "side":
            type = "xz"

        # Compute sectional areas. Each method must compute the sectional spans and the effective chords at each
        # cross-section to use.
        if type == "planform":
            sectional_spans = self.span(type="yz", _sectional=True)
            xsec_chords = [xsec.chord for xsec in self.xsecs]

        elif type == "wetted":
            sectional_spans = self.span(type="yz", _sectional=True)
            xsec_chords = [xsec.chord * xsec.airfoil.perimeter() for xsec in self.xsecs]

        elif type == "xy":
            sectional_spans = self.span(type="y", _sectional=True)
            xsec_chords = [xsec.chord for xsec in self.xsecs]

        elif type == "yz":
            raise ValueError("Area of wing projected to the YZ plane is zero.")

            # sectional_spans = self.span(type="yz", _sectional=True)
            # xsec_chords = [xsec.chord for xsec in self.xsecs]

        elif type == "xz":
            sectional_spans = self.span(type="z", _sectional=True)
            xsec_chords = [xsec.chord for xsec in self.xsecs]

        else:
            raise ValueError("Bad value of `type`!")

        sectional_chords = [
            (inner_chord + outer_chord) / 2
            for inner_chord, outer_chord in zip(xsec_chords[1:], xsec_chords[:-1])
        ]

        sectional_areas = [
            span * chord for span, chord in zip(sectional_spans, sectional_chords)
        ]
        if _sectional:
            return sectional_areas

        half_area = sum(sectional_areas)

        if include_centerline_distance and self.symmetric and len(self.xsecs) > 0:
            half_span_to_centerline = np.inf

            for i in range(len(self.xsecs)):
                quarter_chord_location = self._compute_xyz_of_WingXSec(
                    i,
                    x_nondim=0.25,
                    z_nondim=0,
                )

                half_span_to_centerline = np.minimum(
                    half_span_to_centerline, np.abs(quarter_chord_location[1])
                )

            half_area = half_area + (
                half_span_to_centerline * self.mean_geometric_chord()
            )

        if self.symmetric:  # Returns the total area of both the left and right wing halves on mirrored wings.
            area = 2 * half_area
        else:
            area = half_area

        return area

    def aspect_ratio(
        self,
        type: Literal["geometric", "effective"] = "geometric",
    ) -> float:
        """
        Compute the aspect ratio of the wing, with options for various ways of measuring this.

        * geometric: geometric aspect ratio, computed in the typical fashion (b^2 / S).

        * effective: Differs from the geometric aspect ratio only in the case of symmetric
          wings whose root cross-section is not on the centerline. In these cases, it includes
          the span and area of the fictitious wing center when computing aspect ratio.

        Parameters
        ----------
        type : Literal["geometric", "effective"]
            One of the above options, as a string.

        Returns
        -------
        float
            The aspect ratio of the wing.
        """
        if type == "geometric":
            return self.span() ** 2 / self.area()

        elif type == "effective":
            return self.span(
                type="yz", include_centerline_distance=True
            ) ** 2 / self.area(type="planform", include_centerline_distance=True)

        else:
            raise ValueError("Bad value of `type`!")

    def is_entirely_symmetric(self) -> bool:
        """
        Return whether the wing is totally symmetric.

        To be totally symmetric, every xsec must have symmetric (or undeflected) control
        surfaces. If the wing itself is not mirrored (e.g., a vertical stabilizer), it must
        also lie on the centerline, be untwisted, and have symmetric airfoils.

        Returns
        -------
        bool
            Whether the wing is totally symmetric.
        """
        # Returns a boolean of whether the wing is totally symmetric (i.e.), every xsec has symmetric control surfaces.
        for xsec in self.xsecs:  # To be symmetric, all
            for surf in xsec.control_surfaces:
                if not (surf.symmetric or surf.deflection_deg == 0):
                    return False

        if not self.symmetric:  # If the wing itself isn't mirrored (e.g., vertical stabilizer), check that it's symmetric
            for xsec in self.xsecs:
                if not xsec.xyz_le[1] == 0:  # Surface has to be right on the centerline
                    return False
                if not xsec.twist_deg == 0:  # Surface has to be untwisted
                    return False
                if not np.allclose(
                    xsec.airfoil.local_camber(), 0
                ):  # Surface has to have a symmetric airfoil.
                    return False

        return True

    def mean_geometric_chord(self) -> float:
        """
        Return the mean geometric chord of the wing (S/b).

        Returns
        -------
        float
            The mean geometric chord of the wing (S/b).
        """
        return self.area() / self.span()

    def mean_aerodynamic_chord(self) -> float:
        """
        Compute the length of the mean aerodynamic chord of the wing.

        Uses the generalized methodology described here:
        https://core.ac.uk/download/pdf/79175663.pdf

        Returns
        -------
        float
            The length of the mean aerodynamic chord.
        """
        sectional_areas = self.area(_sectional=True)
        sectional_MAC_lengths = []

        for inner_xsec, outer_xsec in zip(self.xsecs[:-1], self.xsecs[1:]):
            a = inner_xsec.chord
            b = outer_xsec.chord
            section_MAC_length = (2 / 3) * (a**2 + a * b + b**2) / (a + b)

            sectional_MAC_lengths.append(section_MAC_length)

        sectional_MAC_length_area_products = [
            MAC * area
            for MAC, area in zip(
                sectional_MAC_lengths,
                sectional_areas,
            )
        ]

        MAC_length = sum(sectional_MAC_length_area_products) / sum(sectional_areas)

        return MAC_length

    def mean_twist_angle_deg(self) -> float:
        """
        Return the mean twist angle (in degrees) of the wing, weighted by area.

        Returns
        -------
        float
            Mean twist angle (in degrees).
        """

        # The surface between two cross-sections is straight, so the product of chord and twist (not the twist itself)
        # varies linearly along the span.
        sectional_twist_area_products = [
            span
            * (
                inner_xsec.chord * inner_xsec.twist_deg
                + outer_xsec.chord * outer_xsec.twist_deg
            )
            / 2
            for span, inner_xsec, outer_xsec in zip(
                self.span(type="yz", _sectional=True), self.xsecs[1:], self.xsecs[:-1]
            )
        ]

        return sum(sectional_twist_area_products) / sum(self.area(_sectional=True))

    def mean_sweep_angle_deg(self, x_nondim=0.25) -> float:
        """
        Return the mean sweep angle (in degrees) of the wing, relative to the x-axis.

        Positive sweep is backwards, negative sweep is forward.

        This is purely measured from root to tip, with no consideration for the sweep of the
        individual cross-sections in between.

        If the wing is given from one tip to the other (with `symmetric=False`), its root is where it
        crosses the XZ plane, and this is the mean of both halves. For an oblique wing, where one half
        is swept forward and the other one backward, it is the sweep of the last half.

        Parameters
        ----------
        x_nondim : float
            The nondimensional x-coordinate of the cross-section to use for sweep angle
            computation.

            * If you provide 0, it will use the leading edge of the cross-section.

            * If you provide 0.25, it will use the quarter-chord point of the cross-section.

            * If you provide 1, it will use the trailing edge of the cross-section.

        Returns
        -------
        float
            The mean sweep angle, in degrees.
        """
        sweeps = [
            np.arcsind((tip[0] - root[0]) / np.linalg.norm(tip - root))
            for root, tip in self._get_roots_and_tips(self._get_points(x_nondim))
        ]
        is_oblique = sweeps[0] * sweeps[-1] < 0
        return (sweeps[0] + sweeps[-1]) / 2 + is_oblique * (sweeps[-1] - sweeps[0]) / 2

    def mean_dihedral_angle_deg(self, x_nondim=0.25) -> float:
        """
        Return the mean dihedral angle (in degrees) of the wing, relative to the XY plane.

        Positive dihedral is bending up, negative dihedral is bending down.

        This is purely measured from root to tip, with no consideration for the dihedral of the
        individual cross-sections in between.

        If the wing is given from one tip to the other (with `symmetric=False`), its root is where it
        crosses the XZ plane, and this is the mean of both halves.

        Parameters
        ----------
        x_nondim : float
            The nondimensional x-coordinate of the cross-section to use for sweep angle
            computation.

            * If you provide 0, it will use the leading edge of the cross-section.

            * If you provide 0.25, it will use the quarter-chord point of the cross-section.

            * If you provide 1, it will use the trailing edge of the cross-section.

        Returns
        -------
        float
            The mean dihedral angle, in degrees.
        """
        halves = self._get_roots_and_tips(self._get_points(x_nondim))
        if len(halves) == 1:
            ((root, tip),) = halves
            return np.arctan2d(tip[2] - root[2], tip[1] - root[1])
        return sum(
            np.arctan2d(tip[2] - root[2], np.fabs(tip[1] - root[1]))
            for root, tip in halves
        ) / len(halves)

    def aerodynamic_center(
        self, chord_fraction: float = 0.25, _sectional=False
    ) -> np.ndarray | list[np.ndarray]:
        """
        Compute the location of the aerodynamic center of the wing.

        Uses the generalized methodology described here:
        https://core.ac.uk/download/pdf/79175663.pdf

        Parameters
        ----------
        chord_fraction : float
            The position of the aerodynamic center along the MAC, as a fraction of MAC length.

            Typically, this value (denoted `h_0` in the literature) is 0.25 for a subsonic
            wing. However, wing-fuselage interactions can cause a forward shift to a value more
            like 0.1 or less. Citing Cook, Michael V., "Flight Dynamics Principles", 3rd Ed.,
            Sect. 3.5.3 "Controls-fixed static stability". PDF:
            https://www.sciencedirect.com/science/article/pii/B9780080982427000031
        _sectional : bool
            A boolean. If False, returns the overall aerodynamic center. If True, returns a
            list of the aerodynamic centers of each of the `n-1` lofted sections (between the
            `n` wing cross-sections in wing.xsec).

        Returns
        -------
        np.ndarray | list[np.ndarray]
            The (x, y, z) coordinates of the aerodynamic center of the wing.
        """
        sectional_areas = self.area(_sectional=True)
        sectional_ACs = []

        for i, (inner_xsec, outer_xsec) in enumerate(
            zip(self.xsecs[:-1], self.xsecs[1:])
        ):
            a = inner_xsec.chord
            b = outer_xsec.chord
            section_MAC_length = (2 / 3) * (a**2 + a * b + b**2) / (a + b)
            section_MAC_le = inner_xsec.xyz_le + (
                outer_xsec.xyz_le - inner_xsec.xyz_le
            ) * (a + 2 * b) / (3 * (a + b))

            ### Compute the AC offset vector and rotate it by the local twist angle
            ac_offset_unrotated = np.array(
                [
                    chord_fraction * section_MAC_length,
                    0,
                    0,
                ]
            )

            # Compute the average twist for this section
            section_twist = (inner_xsec.twist_deg + outer_xsec.twist_deg) / 2

            # Compute the twist axis: YZ-projected span direction, normalized
            span_vector = outer_xsec.xyz_le - inner_xsec.xyz_le
            span_yz = np.array([0, span_vector[1], span_vector[2]])

            if self._section_has_span(i):
                # Rotate if there's a valid twist axis
                twist_axis = span_yz / np.linalg.norm(span_yz)
                rot = np.rotation_matrix_3D(section_twist * pi / 180, twist_axis)
                ac_offset = rot @ ac_offset_unrotated
            else:
                # Degenerate case: span is purely in X direction, no twist axis defined
                ac_offset = ac_offset_unrotated

            section_AC = section_MAC_le + ac_offset

            sectional_ACs.append(section_AC)

        if _sectional:
            return sectional_ACs

        sectional_AC_area_products = [
            AC * area
            for AC, area in zip(
                sectional_ACs,
                sectional_areas,
            )
        ]

        aerodynamic_center = sum(sectional_AC_area_products) / sum(sectional_areas)

        if self.symmetric:
            aerodynamic_center[1] = 0

        return aerodynamic_center

    def taper_ratio(self) -> float:
        """
        Compute the taper ratio of the Wing.

        Strictly speaking, only valid for trapezoidal wings. If the wing is given from one tip to the
        other (with `symmetric=False`), its root is where it crosses the XZ plane, and this is the mean
        of both halves.

        Returns
        -------
        float
            Taper ratio of the Wing.
        """
        halves = self._get_roots_and_tips([xsec.chord for xsec in self.xsecs])
        return sum(tip / root for root, tip in halves) / len(halves)

    def volume(self, _sectional: bool = False) -> float | list[float]:
        """
        Compute the volume of the Wing.

        Parameters
        ----------
        _sectional : bool
            A boolean. If False, returns the total volume. If True, returns a list of volumes
            for each of the `n-1` lofted sections (between the `n` wing cross-sections in
            wing.xsec).

        Returns
        -------
        float | list[float]
            The computed volume.
        """
        xsec_areas = [xsec.xsec_area() for xsec in self.xsecs]
        separations = self.span(type="yz", _sectional=True)

        sectional_volumes = [
            separation / 3 * (area_a + area_b + (area_a * area_b + 1e-100) ** 0.5)
            for area_a, area_b, separation in zip(
                xsec_areas[1:], xsec_areas[:-1], separations
            )
        ]

        volume = sum(sectional_volumes)

        if self.symmetric:
            volume *= 2

        if _sectional:
            return sectional_volumes
        else:
            return volume

    def mass_properties(
        self,
        density: Scalar = 0.0,
        areal_density: Scalar = 0.0,
        linear_density: Scalar = 0.0,
    ) -> MassProperties:
        """
        Compute the mass, center of gravity, and inertia of the wing from its shape.

        The mass is the sum of up to three parts, each with a uniform density: a solid inside, a
        skin, and a line along the span (e.g., a spar). The shape is that of the airfoils with their
        chord and twist, with straight lines between the cross-sections, and without deflections of
        the control surfaces. If the wing is symmetric, both sides are included.

        For typical densities, see `material_densities` and `material_areal_densities` in
        `aerosandbox.library.mass_structural`.

        Parameters
        ----------
        density : Scalar
            Mass per volume of the inside [kg/m^3], e.g., of a foam core.
        areal_density : Scalar
            Mass per area of the skin [kg/m^2]. The skin covers the upper and the lower surface
            (and the trailing edge, if it is blunt), but not the flat ends at the root and the tip.
        linear_density : Scalar
            Mass per length along the quarter-chord line [kg/m], e.g., of a spar.

        Returns
        -------
        MassProperties
            The mass properties, in geometry axes. To add other parts, use `+`.

        Examples
        --------
        >>> airfoil = asb.Airfoil("sd7037")
        >>> wing = asb.Wing(
        >>>     symmetric=True,
        >>>     xsecs=[
        >>>         asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=airfoil),
        >>>         asb.WingXSec(xyz_le=[0.05, 1, 0.1], chord=0.12, airfoil=airfoil),
        >>>     ],
        >>> )
        >>> # A core of foam, covered with glass and epoxy, with a carbon tube as the spar
        >>> wing.mass_properties(density=30, areal_density=0.1, linear_density=0.05)
        """
        airfoils = [xsec.airfoil for xsec in self.xsecs]
        coordinates = [airfoil.coordinates for airfoil in airfoils]
        if not (
            all(airfoil is airfoils[0] for airfoil in airfoils)
            or (
                not _is_symbolic(coordinates, recursive=True)
                and all(np.array_equal(c, coordinates[0]) for c in coordinates)
            )
        ):
            # The points of different airfoils must correspond to each other
            airfoils = [_resample_airfoil(airfoil) for airfoil in airfoils]

        outlines = []
        for i, (xsec, airfoil) in enumerate(zip(self.xsecs, airfoils)):
            xg_local, _, zg_local = self._compute_frame_of_WingXSec(i)
            x = xsec.chord * airfoil.x()
            z = xsec.chord * airfoil.y()
            outlines.append(
                np.stack(
                    [
                        xsec.xyz_le[j] + x * xg_local[j] + z * zg_local[j]
                        for j in range(3)
                    ],
                    axis=1,
                )
            )

        mass_props = _mass_properties_of_loft(
            outlines=outlines,
            center_line=self.mesh_line(x_nondim=0.25, add_camber=False),
            density=density,
            areal_density=areal_density,
            linear_density=linear_density,
            name=f"Wing '{self.name}'",
        )

        if self.symmetric:
            mirrored = mass_props.copy()
            mirrored.y_cg = -mirrored.y_cg
            mirrored.Ixy = -mirrored.Ixy
            mirrored.Iyz = -mirrored.Iyz
            mass_props = mass_props + mirrored

        return mass_props

    def get_control_surface_names(self) -> list[str]:
        """
        Get the names of all control surfaces on this wing.

        Returns
        -------
        list[str]
            A list of control surface names. A name that is used in several sections, such as that
            of a flap that spans them, appears once.
        """
        return list(
            dict.fromkeys(
                control_surface.name
                for xsec in self.xsecs
                for control_surface in xsec.control_surfaces
            )
        )

    @renamed_arguments
    def set_control_surface_deflections(
        self,
        *,
        deflections_deg: dict[str, float],
    ) -> None:
        """
        Set the deflection of all control surfaces on this wing, based on the provided mapping.

        Parameters
        ----------
        deflections_deg : dict[str, float]
            A dictionary mapping control surface names to their deflection angles, in degrees.

            Note: control surface names are set in the asb.ControlSurface constructor.

        Returns
        -------
        None
            Modifies the control surfaces in-place.
        """
        for xsec in self.xsecs:
            for control_surface in xsec.control_surfaces:
                if control_surface.name in deflections_deg.keys():
                    control_surface.deflection_deg = deflections_deg[
                        control_surface.name
                    ]

    def control_surface_area(
        self,
        by_name: str | None = None,
        type: Literal["planform", "wetted", "xy", "projected", "top", "xz", "side"]
        | None = "planform",
    ) -> float:
        """
        Compute the total area of all control surfaces on this wing, optionally filtered by name.

        Control surfaces are defined on a section-by-section basis, and are defined in the
        WingXSec constructor using its `control_surfaces` argument.

        Note: If redundant control surfaces are defined (e.g., elevons, as defined by separate
        ailerons + elevator), the area will be duplicated.

        If the wing is symmetric, control surfaces on both left/right sides are included in
        order to obtain the full area.

        Parameters
        ----------
        by_name : str | None
            If not None, only control surfaces with this name will be included in the area
            calculation.

            Note: control surface names are set in the asb.ControlSurface constructor.
        type : Literal["planform", "wetted", "xy", "projected", "top", "xz", "side"] | None
            One of the following options, as a string:

            * "planform" (default): First, lofts a quadrilateral mean camber surface between
              each WingXSec. Then, computes the area of each of these sectional surfaces.
              Then, computes what fraction of this area is control surface. Then, sums up all
              the areas and returns it. When airplane designers refer to "control surface
              area" (in the absence of any other qualifiers), this is typically what they mean.

            * "wetted": Computes the actual surface area of the control surface that is in
              contact with the air. Will typically be a little more than double the "planform"
              area above; intuitively, this is because it adds both the "top" and "bottom"
              surface areas. Accounts for airfoil thickness/shape effects.

            * "xy" or "projected" or "top": Same as "planform", but each sectional surface is
              projected onto the XY plane (i.e., top-down view) before computing the areas.
              Note that if you try to use this method with a vertically-oriented wing, like
              most vertical stabilizers, you will get an area near zero.

            * "xz" or "side": Same as "planform", but each sectional surface is projected onto
              the XZ plane before computing the areas.

        Returns
        -------
        float
            The total control surface area.
        """
        sectional_areas = self.area(
            type=type, include_centerline_distance=False, _sectional=True
        )

        control_surface_area = 0.0

        for xsec, sect_area in zip(self.xsecs[:-1], sectional_areas):
            for control_surface in xsec.control_surfaces:
                if (by_name is None) or (control_surface.name == by_name):
                    if control_surface.trailing_edge:
                        control_surface_chord_fraction = np.maximum(
                            1 - control_surface.hinge_point, 0
                        )
                    else:
                        control_surface_chord_fraction = np.maximum(
                            control_surface.hinge_point, 0
                        )

                    control_surface_area += control_surface_chord_fraction * sect_area

        if self.symmetric:
            control_surface_area *= 2

        return control_surface_area

    def mesh_body(
        self,
        method: Literal["tri", "quad"] = "quad",
        chordwise_resolution: int = 36,
        chordwise_spacing_function_per_side: Callable[
            [float, float, int], np.ndarray
        ] = np.cosspace,
        mesh_surface: bool = True,
        mesh_tips: bool = True,
        mesh_trailing_edge: bool = True,
        mesh_symmetric: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Mesh the outer mold line surface of the wing.

        This is the shape without control deflections, as the analyses use it. (`Airplane.draw()` and the exports show
        them.)

        Uses the `(points, faces)` standard mesh format. For reference on this format, see the
        documentation in `aerosandbox.geometry.mesh_utilities`.

        Order of faces:

        * On the right wing (or, if `Wing.symmetric` is `False`, just the wing itself):

            * If `mesh_surface` is `True`:

                * First face is nearest the top-side trailing edge of the wing root.

                * Proceeds chordwise, along the upper surface of the wing from back to front.
                  Upon reaching the leading edge, continues along the lower surface of the wing
                  from front to back.

                * Then, repeats this process for the next spanwise slice of the wing, and so
                  on.

            * If `mesh_trailing_edge` is `True`:

                * Continues by meshing the trailing edge of the wing. Meshes the inboard
                  trailing edge first, then proceeds spanwise to the outboard trailing edge.

            * If `mesh_tips` is `True`:

                * Continues by meshing the wing tips. Meshes the inboard tip first, then meshes
                  the outboard tip.

                * Within each tip, meshes from the

        Parameters
        ----------
        method : Literal["tri", "quad"]
            One of the following options, as a string:

            * "tri": Triangular mesh.

            * "quad": Quadrilateral mesh.
        chordwise_resolution : int
            Number of points to use per wing chord, per wing section.
        chordwise_spacing_function_per_side : Callable[[float, float, int], np.ndarray]
            A function that determines how to space points in the chordwise direction along the
            top and bottom surfaces. Common values would be `np.linspace` or `np.cosspace`, but
            it can be any function with the call signature `f(a, b, n)` that returns a spaced
            array of `n` points between `a` and `b`. [function]
        mesh_surface : bool
            If True, includes the actual wing surface in the mesh.
        mesh_tips : bool
            If True, includes the wing tips (both on the inboard-most section and on the
            outboard-most section) in the mesh.
        mesh_trailing_edge : bool
            If True, includes the wing trailing edge in the mesh, if the trailing-edge
            thickness is nonzero.
        mesh_symmetric : bool
            Has no effect if the wing is not symmetric. If the wing is symmetric, this
            determines whether the generated mesh is also symmetric, or if only one side of the
            wing (right side) is meshed.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Standard unstructured mesh format: A tuple of `points` and `faces`, where:

            * `points` is a `n x 3` array of points, where `n` is the number of points in the
              mesh.

            * `faces` is a `m x 3` array of faces if `method` is "tri", or a `m x 4` array of
              faces if `method` is "quad".

                * Each row of `faces` is a list of indices into `points`, which specifies a
                  face. The normal vectors of all faces point outward (by the right-hand rule).
        """

        airfoil_nondim_coordinates = np.array(
            [
                xsec.airfoil.repanel(
                    n_points_per_side=chordwise_resolution + 1,
                    spacing_function_per_side=chordwise_spacing_function_per_side,
                ).coordinates
                for xsec in self.xsecs
            ]
        )

        x_nondim = airfoil_nondim_coordinates[:, :, 0].T
        y_nondim = airfoil_nondim_coordinates[:, :, 1].T
        frames = [self._compute_frame_of_WingXSec(i) for i in range(len(self.xsecs))]

        spanwise_strips = []
        for x_n, y_n in zip(x_nondim, y_nondim):
            spanwise_strips.append(
                np.stack(
                    self.mesh_line(
                        x_nondim=x_n,
                        z_nondim=y_n,
                        add_camber=False,
                        _frames=frames,
                    ),
                    axis=0,
                )
            )

        points = np.concatenate(spanwise_strips, axis=0)

        faces = []

        num_i = len(self.xsecs) - 1
        num_j = len(spanwise_strips) - 1

        def index_of(iloc, jloc):
            return iloc + jloc * (num_i + 1)

        def add_face(*indices):
            entry = list(indices)
            if method == "quad":
                faces.append(entry)
            elif method == "tri":
                faces.append([entry[0], entry[1], entry[3]])
                faces.append([entry[1], entry[2], entry[3]])

        if mesh_surface:
            for i in range(num_i):
                for j in range(num_j):
                    add_face(
                        index_of(i, j),
                        index_of(i + 1, j),
                        index_of(i + 1, j + 1),
                        index_of(i, j + 1),
                    )

        if mesh_tips:
            for j in range(num_j // 2):
                add_face(  # Mesh the root face
                    index_of(0, num_j - j),
                    index_of(0, j),
                    index_of(0, j + 1),
                    index_of(0, num_j - j - 1),
                )
                add_face(  # Mesh the tip face
                    index_of(num_i, num_j - j),
                    index_of(num_i, num_j - j - 1),
                    index_of(num_i, j + 1),
                    index_of(num_i, j),
                )
        if mesh_trailing_edge:
            for i in range(num_i):
                add_face(
                    index_of(i, 0),
                    index_of(i, num_j),
                    index_of(i + 1, num_j),
                    index_of(i + 1, 0),
                )

        faces = np.array(faces)

        if mesh_symmetric and self.symmetric:
            flipped_points = np.multiply(points, np.array([[1, -1, 1]]))

            # Mirroring turns the faces inside out, so the order of their vertices is reversed.
            points, faces = mesh_utils.stack_meshes(
                (points, faces), (flipped_points, faces[:, ::-1])
            )

        return points, faces

    def mesh_thin_surface(
        self,
        method: Literal["tri", "quad"] = "tri",
        chordwise_resolution: int = 36,
        chordwise_spacing_function: Callable[
            [float, float, int], np.ndarray
        ] = np.cosspace,
        add_camber: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Mesh the mean camber line of the wing as a thin-sheet body.

        Uses the `(points, faces)` standard mesh format. For reference on this format, see the
        documentation in `aerosandbox.geometry.mesh_utilities`.

        Order of faces:

        * On the right wing (or, if `Wing.symmetric` is `False`, just the wing itself):

            * First face is the face nearest the leading edge of the wing root.
            * Proceeds along a chordwise strip to the trailing edge.
            * Then, goes to the subsequent spanwise location and does another chordwise strip,
              et cetera until we get to the wing tip. Sections without a span (i.e., steps in
              chord) have no faces.

        * On the left wing (applicable only if `Wing.symmetric` is `True`):

            * Same order: Starts at the root leading edge, goes in chordwise strips.

        Order of vertices within each face:

        * On the right wing (or, if `Wing.symmetric` is `False`, just the wing itself):

            * Front-left
            * Back-left
            * Back-right
            * Front-right

        * On the left wing (applicable only if `Wing.symmetric` is `True`):

            * Front-left
            * Back-left
            * Back-right
            * Front-right

        Parameters
        ----------
        method : Literal["tri", "quad"]
            A string, which determines whether to mesh the wing as a series of quadrilaterals
            or triangles.

            * "quad" meshes the wing as a series of quadrilaterals.

            * "tri" meshes the wing as a series of triangles.
        chordwise_resolution : int
            Determines the number of chordwise panels to use in the meshing. [int]
        chordwise_spacing_function : Callable[[float, float, int], np.ndarray]
            Determines how to space the chordwise panels. Can be `np.linspace` or
            `np.cosspace`, or any other function of the call signature `f(a, b, n)` that
            returns a spaced array of `n` points between `a` and `b`. [function]
        add_camber : bool
            Controls whether to mesh the thin surface with camber (i.e., mean camber line), or
            to just mesh the flat planform. [bool]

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
        if len(self.xsecs) == 0:
            raise ValueError(f"Wing '{self.name}' has no cross-sections.")

        x_nondim = chordwise_spacing_function(0, 1, chordwise_resolution + 1)
        frames = [self._compute_frame_of_WingXSec(i) for i in range(len(self.xsecs))]
        if add_camber:
            cambers = [xsec.airfoil.local_camber(x_nondim) for xsec in self.xsecs]

        spanwise_strips = []
        for i, x_n in enumerate(x_nondim):
            spanwise_strips.append(
                np.stack(
                    self.mesh_line(
                        x_nondim=x_n,
                        z_nondim=[camber[i] for camber in cambers] if add_camber else 0,
                        add_camber=False,  # It is in `z_nondim` already
                        _frames=frames,
                    ),
                    axis=0,
                )
            )

        points = np.concatenate(spanwise_strips)

        faces = []

        num_i = np.length(spanwise_strips[0])  # spanwise
        num_j = np.length(spanwise_strips)  # chordwise

        def index_of(iloc, jloc):
            return iloc + jloc * num_i

        def add_face(*indices):
            entry = list(indices)
            if method == "quad":
                faces.append(entry)
            elif method == "tri":
                faces.append([entry[0], entry[1], entry[3]])
                faces.append([entry[1], entry[2], entry[3]])

        sections = [i for i in range(num_i - 1) if self._section_has_span(i)]

        for i in sections:
            for j in range(num_j - 1):
                add_face(  # On right wing:
                    index_of(i, j),  # Front-left
                    index_of(i, j + 1),  # Back-left
                    index_of(i + 1, j + 1),  # Back-right
                    index_of(i + 1, j),  # Front-right
                )

        if self.symmetric:
            index_offset = np.length(points)

            points = np.concatenate(
                [points, np.multiply(points, np.array([[1, -1, 1]]))]
            )

            def index_of(iloc, jloc):
                return index_offset + iloc + jloc * num_i

            for i in sections:
                for j in range(num_j - 1):
                    add_face(  # On left wing:
                        index_of(i + 1, j),  # Front-left
                        index_of(i + 1, j + 1),  # Back-left
                        index_of(i, j + 1),  # Back-right
                        index_of(i, j),  # Front-right
                    )

        faces = np.array(faces)

        return points, faces

    def mesh_line(
        self,
        x_nondim: float | Sequence[float] = 0.25,
        z_nondim: float | Sequence[float] = 0,
        add_camber: bool = True,
        _frames: list[tuple] | None = None,
    ) -> list[np.ndarray]:
        """
        Mesh a line that goes through each of the WingXSec objects in this wing.

        Parameters
        ----------
        x_nondim : float | Sequence[float]
            The nondimensional (chord-normalized) x-coordinate that the line should go through.
            Can either be a single value used at all cross-sections, or can be an iterable of
            values to be used at the respective cross-sections.
        z_nondim : float | Sequence[float]
            The nondimensional (chord-normalized) y-coordinate that the line should go through.
            Here, y-coordinate means the "vertical" component (think standard 2D airfoil axes).
            Can either be a single value used at all cross-sections, or can be an iterable of
            values to be used at the respective cross sections.
        add_camber : bool
            Controls whether the camber of each cross-section's airfoil should be added to the
            line or not. Essentially modifies `z_nondim` to be `z_nondim + camber`.

        Returns
        -------
        list[np.ndarray]
            A list of points, where each point is a 3-element array of the form `[x, y, z]`.
            Goes from the root to the tip. Ignores any wing symmetry (e.g., only gives one
            side).
        """
        points_on_line: list[np.ndarray] = []

        try:
            if len(x_nondim) != len(self.xsecs):
                raise ValueError(
                    f"If `x_nondim` is an iterable, it should be the same length as `Wing.xsecs` ({len(self.xsecs)})."
                )
        except TypeError:
            pass

        try:
            if len(z_nondim) != len(self.xsecs):
                raise ValueError(
                    f"If `z_nondim` is an iterable, it should be the same length as `Wing.xsecs` ({len(self.xsecs)})."
                )
        except TypeError:
            pass

        for i, xsec in enumerate(self.xsecs):
            try:
                xsec_x_nondim = x_nondim[i]
            except (TypeError, IndexError):
                xsec_x_nondim = x_nondim

            try:
                xsec_z_nondim = z_nondim[i]
            except (TypeError, IndexError):
                xsec_z_nondim = z_nondim

            if add_camber:
                xsec_z_nondim = xsec_z_nondim + xsec.airfoil.local_camber(
                    x_over_c=xsec_x_nondim
                )

            points_on_line.append(
                self._compute_xyz_of_WingXSec(
                    i,
                    x_nondim=xsec_x_nondim,
                    z_nondim=xsec_z_nondim,
                    frame=None if _frames is None else _frames[i],
                )
            )

        return points_on_line

    def draw(self, *args, **kwargs):
        """
        Draw the wing; an alias for Airplane.draw().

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

        return Airplane(wings=[self]).draw(*args, **kwargs)

    def draw_wireframe(self, *args, **kwargs):
        """
        Draw a wireframe of the wing; an alias for Airplane.draw_wireframe().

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

        return Airplane(wings=[self]).draw_wireframe(*args, **kwargs)

    def draw_three_view(self, *args, **kwargs):
        """
        Draw a three-view of the wing; an alias for Airplane.draw_three_view().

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

        return Airplane(wings=[self]).draw_three_view(*args, **kwargs)

    def subdivide_sections(
        self,
        ratio: int,
        spacing_function: Callable[[float, float, int], np.ndarray] = np.linspace,
    ) -> "Wing":
        """
        Generate a new Wing that subdivides the existing sections of this Wing into smaller ones.

        Splits each section into N=`ratio` smaller sub-sections by inserting new cross-sections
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
        Wing
            A new Wing object with subdivided sections.
        """
        if not (ratio >= 2 and isinstance(ratio, int)):
            raise ValueError("`ratio` must be an integer greater than or equal to 2.")
        if len(self.xsecs) == 0:
            raise ValueError(f"Wing '{self.name}' has no cross-sections.")

        new_xsecs = []
        span_fractions_along_section = spacing_function(0, 1, ratio + 1)[:-1]

        for i, (xsec_a, xsec_b) in enumerate(zip(self.xsecs[:-1], self.xsecs[1:])):
            has_span = self._section_has_span(i)

            for s in span_fractions_along_section:
                if s == 0:
                    new_xsecs.append(copy.copy(xsec_a))
                    continue

                a_weight = 1 - s
                b_weight = s

                # The surface between two cross-sections is ruled, so the vector from the leading to
                # the trailing edge varies linearly. (The twist angle does not, if the wing tapers.)
                chord_x, chord_z = [
                    xsec_a.chord * function(xsec_a.twist_deg) * a_weight
                    + xsec_b.chord * function(xsec_b.twist_deg) * b_weight
                    for function in (np.cosd, np.sind)
                ]

                xyz_le = xsec_a.xyz_le * a_weight + xsec_b.xyz_le * b_weight
                if not has_span:  # Keep the same expressions, so that it still has none
                    xyz_le = np.array([xyz_le[0], xsec_a.xyz_le[1], xsec_a.xyz_le[2]])

                new_xsecs.append(
                    WingXSec(
                        xyz_le=xyz_le,
                        chord=(chord_x**2 + chord_z**2) ** 0.5,
                        twist_deg=np.arctan2d(chord_z, chord_x),
                        airfoil=_get_airfoil_of_loft(xsec_a, xsec_b, s),
                        control_surfaces=xsec_a.control_surfaces,
                        analysis_specific_options=xsec_a.analysis_specific_options,
                    )
                )

        new_xsecs.append(copy.copy(self.xsecs[-1]))
        for xsec in new_xsecs:  # So that each can be deflected on its own
            xsec.control_surfaces = [surf.copy() for surf in xsec.control_surfaces]

        return Wing(
            name=self.name,
            xsecs=new_xsecs,
            symmetric=self.symmetric,
            color=self.color,
            analysis_specific_options=self.analysis_specific_options,
        )

    def _with_deflected_shape(self) -> list["Wing"]:
        """
        Return this wing with its control surface deflections as a part of its shape.

        This is for drawings and exports only. (Analyses use the undeflected shape, and model the
        effect of the deflections.)

        As in the analyses, a control surface extends from its cross-section to the next one. Where
        the deflection changes from one section to the next, there are two cross-sections at the same
        place, i.e., a step. Leading-edge control surfaces are not deflected.

        Returns
        -------
        list["Wing"]
            Normally, a list of one wing (this wing itself, if nothing is deflected). If the left and
            right sides of a symmetric wing differ, a list of its right half and its left half.
        """

        def get_deflections(section_index: int, side: int) -> dict[float, float]:
            """Map hinge points to (nonzero) deflections, for a section on the right (1) or left (-1)."""
            deflections: dict[float, float] = {}
            for surf in self.xsecs[section_index].control_surfaces:
                if surf.trailing_edge:
                    sign = 1 if surf.symmetric else side
                    deflections[surf.hinge_point] = (
                        deflections.get(surf.hinge_point, 0)
                        + sign * surf.deflection_deg
                    )
            return {k: v for k, v in deflections.items() if v != 0}

        def deflect(xsec: "WingXSec", deflections: dict[float, float]) -> "WingXSec":
            if not deflections:
                return xsec
            airfoil = xsec.airfoil
            for hinge_point in sorted(deflections, reverse=True):  # From back to front
                airfoil = airfoil.add_control_surface(
                    deflection_deg=deflections[hinge_point], hinge_point_x=hinge_point
                )
            # Rescale, so that the trailing edge is at x/c = 1 again
            x_TE = (airfoil.x()[0] + airfoil.x()[-1]) / 2
            new_xsec = xsec.copy()
            new_xsec.airfoil = airfoil.scale(1 / x_TE, 1 / x_TE)
            new_xsec.chord = xsec.chord * x_TE
            return new_xsec

        n_sections = len(self.xsecs) - 1
        sides = [1, -1] if self.symmetric else [1]
        deflections = {
            side: [get_deflections(i, side) for i in range(n_sections)]
            for side in sides
        }
        if not any(any(d) for d in deflections.values()):
            return [self]

        def make_wing(side: int) -> "Wing":
            new_wing = self.copy()
            new_wing.xsecs = []
            for i, xsec in enumerate(self.xsecs):
                neighbors = deflections[side][max(i - 1, 0) : i + 1]
                if len(neighbors) == 2 and neighbors[0] == neighbors[1]:
                    neighbors = neighbors[:1]
                new_wing.xsecs.extend(deflect(xsec, d) for d in neighbors)
            return new_wing

        right = make_wing(1)
        if not self.symmetric or deflections[1] == deflections[-1]:
            return [right]

        left = make_wing(-1)
        left.xsecs = [xsec.copy() for xsec in reversed(left.xsecs)]  # From tip to root
        for xsec in left.xsecs:
            xsec.xyz_le = xsec.xyz_le * np.array([1, -1, 1])
        right.symmetric = False
        left.symmetric = False
        return [right, left]

    def _compute_xyz_le_of_WingXSec(self, index: int):
        return self.xsecs[index].xyz_le

    def _compute_xyz_te_of_WingXSec(self, index: int):
        return self._compute_xyz_of_WingXSec(
            index,
            x_nondim=1,
            z_nondim=0,
        )

    def _compute_xyz_of_WingXSec(
        self,
        index,
        x_nondim,
        z_nondim,
        frame=None,
    ):
        """Compute a point in geometry axes. If the frame of the WingXSec is known already, give it, as it is slow."""
        if frame is None:
            frame = self._compute_frame_of_WingXSec(index)
        xg_local, _, zg_local = frame
        origin = self.xsecs[index].xyz_le
        xsec = self.xsecs[index]
        return origin + (
            x_nondim * xsec.chord * xg_local + z_nondim * xsec.chord * zg_local
        )

    def _get_points(self, x_nondim: float) -> list[np.ndarray]:
        """Compute a point on the chord line of each cross-section, in geometry axes [m]."""
        return [
            self._compute_xyz_of_WingXSec(i, x_nondim=x_nondim, z_nondim=0)
            for i in range(len(self.xsecs))
        ]

    def _has_two_halves(self):
        """
        Return whether a wing with `symmetric=False` runs from one side of the airplane to the other.

        Returns
        -------
        bool | cas.MX | cas.SX
            False for a wing with `symmetric=True`. If this depends on the values of optimization
            variables, an expression.
        """
        if self.symmetric:
            return False
        product = self.xsecs[0].xyz_le[1] * self.xsecs[-1].xyz_le[1]
        if isinstance(product, (cas.MX, cas.SX)):
            has_two_halves = product < 0
            product, simplified = _simplify([product, has_two_halves])
            if not product.is_constant():
                # The sign of the product can be known anyway, such as that of a square
                return bool(simplified) if simplified.is_constant() else has_two_halves
        return bool(float(product) < -1e-16)  # Not for a fin with rounding errors in y

    def _get_roots_and_tips(self, values: list) -> list[tuple]:
        """
        From a value at each cross-section, such as the chord, get those at the root and the tip.

        Parameters
        ----------
        values : list
            A value for each cross-section: a scalar, or an array.

        Returns
        -------
        list[tuple]
            A pair of values, at the root and at the tip, for each half of the wing. A wing with
            `symmetric=False` that runs from one side of the airplane to the other has two halves, which
            meet where it crosses the XZ plane. Any other wing has one, from its first to its last
            cross-section. (If this depends on optimization variables, there are always two, which are
            equal in the second case.)
        """
        first, last = values[0], values[-1]
        y = [xsec.xyz_le[1] for xsec in self.xsecs]
        has_two_halves = self._has_two_halves()
        if has_two_halves is False:
            return [(first, last)]

        # Usually, one section touches the XZ plane, or two that share a cross-section, which give the same value.
        root, n_sections = 0, 1e-100
        for (y_a, y_b), (a, b) in zip(pairwise(y), pairwise(values)):
            touches_plane = np.where(y_a * y_b <= 0, 1, 0)
            root = root + touches_plane * (a + y_a / (y_a - y_b + 1e-100) * (b - a))
            n_sections = n_sections + touches_plane
        root = root / n_sections

        if np.is_symbolic(has_two_halves):
            root = np.where(has_two_halves, root, first)
            first = np.where(has_two_halves, first, last)
        return [(root, first), (root, last)]

    def _section_has_span(self, index: int) -> bool:
        """
        Return whether a section has a span, i.e., whether its two xsecs differ in y or z.

        A section without one is a step in the wing (e.g., in chord). It has no area, so analyses
        skip it. For symbolic geometry, a section has no span only if y and z are the same
        expressions in both xsecs. If they can differ for some values of the variables, it has one.

        Parameters
        ----------
        index : int
            Which section to check. Section `i` lies between xsecs `i` and `i+1`.

        Returns
        -------
        bool
            Whether the section has a span.
        """
        yz_a, yz_b = [self.xsecs[i].xyz_le[1:] for i in (index, index + 1)]
        span_squared = np.sum((yz_b - yz_a) ** 2)
        if not isinstance(span_squared, (cas.MX, cas.SX)):
            return bool(span_squared > 1e-16)

        def is_same(a, b):
            return cas.is_equal(a, b, 5)  # Also if the same formula was written twice

        if all(is_same(yz_a[i], yz_b[i]) for i in range(2)):
            return False

        yz_a, yz_b = _simplify([yz_a, yz_b])

        def is_same_scalar(a, b):
            difference = a - b
            if difference.is_constant():
                return abs(float(difference)) <= 1e-8
            return is_same(a, b)

        return not all(is_same_scalar(yz_a[i], yz_b[i]) for i in range(2))

    def _warn_if_upside_down(self) -> None:
        """
        Warn, once per wing, if it is upside down here but upright in AeroSandbox 5.0, so that its results differ: if it
        runs toward -y from its first cross-section to its last (or toward -z, if y stays the same), symmetric or not,
        and has twist, a cambered airfoil or a control surface. (Here, the frames of its cross-sections follow the order
        of these, see `_compute_frame_of_WingXSec()`.) A direction that depends on variables doesn't warn.
        """
        if (
            len(self.xsecs) < 2  # The analysis raises its own error
            or _warned_upside_down.get(id(self)) is self
        ):
            return
        direction = self.xsecs[-1].xyz_le - self.xsecs[0].xyz_le
        y, z = direction[1], direction[2]
        if np.is_symbolic(y) or not (
            y < 0 or (y == 0 and not np.is_symbolic(z) and z < 0)
        ):
            return

        def is_cambered(airfoil) -> bool:
            # Below 1e-4 of the chord, it is noise in the coordinates of a symmetric airfoil, such as sd8020's 5e-6
            camber = airfoil.local_camber()
            return np.is_symbolic(camber) or np.max(np.abs(camber)) > 1e-4

        if not any(
            np.is_symbolic(xsec.twist_deg)
            or np.any(xsec.twist_deg != 0)
            or xsec.control_surfaces
            or is_cambered(xsec.airfoil)
            for xsec in self.xsecs
        ):
            return
        _warned_upside_down[id(self)] = self
        towards = "-y" if y < 0 else "-z"
        _version5.warn(
            f"Wing '{self.name}' runs toward {towards}, from its first cross-section to its last, so here it is upside "
            f"down: a positive `twist_deg` turns its nose down, and its camber and control surfaces act upside down "
            f"too. In AeroSandbox 5.0, it is upright whatever the order of its cross-sections, which changes its "
            f"results. For the same wing in both versions, give its cross-sections in the other order, so that it runs "
            f"toward {towards.replace('-', '+')}: for a left wing, from tip to root; for a symmetric wing, from root to "
            f"tip. To keep the results of this version, flip the signs as well: negate `twist_deg` and "
            f"`deflection_deg`, and turn the airfoils over with `airfoil.scale(1, -1)`."
        )

    def _compute_frame_of_WingXSec(
        self, index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the local reference frame of a particular cross-section (XSec) of this wing.

        Parameters
        ----------
        index : int
            Which cross-section (as indexed in Wing.xsecs) should we get the frame of?

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            A tuple of (xg_local, yg_local, zg_local), where each entry refers to the
            respective (normalized) axis of the local reference frame of the WingXSec. Given
            in geometry axes.
        """

        def first_span_direction(section_indices):
            """
            Return the YZ-projected, normalized span vector of the first section that has a span.
            Returns None if there is no such section.
            """
            for i in section_indices:
                if self._section_has_span(i):
                    vector = self.xsecs[i + 1].xyz_le - self.xsecs[i].xyz_le
                    YZ_magnitude = (vector[1] ** 2 + vector[2] ** 2) ** 0.5
                    return np.array([0, vector[1], vector[2]]) / YZ_magnitude
            return None

        ### Compute the untwisted reference frame
        xg_local = np.array([1, 0, 0])

        n_sections = len(self.xsecs) - 1
        if index < 0:
            index = index + len(self.xsecs)
        vector_before = first_span_direction(range(index - 1, -1, -1))
        vector_after = first_span_direction(range(index, n_sections))

        if vector_before is None and vector_after is None:
            raise ValueError(
                f"Wing '{self.name}' has no span: its cross-sections must differ in y or z."
            )
        elif vector_before is None:
            yg_local = vector_after
            z_scale = 1
        elif vector_after is None:
            yg_local = vector_before
            z_scale = 1
        else:
            span_vector = (vector_before + vector_after) / 2
            yg_local = span_vector / np.linalg.norm(span_vector)
            cos_vectors = np.linalg.inner(vector_before, vector_after)
            z_scale = np.sqrt(2 / (cos_vectors + 1))

        zg_local = np.cross(xg_local, yg_local) * z_scale

        ### Twist the reference frame by the WingXSec twist angle
        rot = np.rotation_matrix_3D(self.xsecs[index].twist_deg * pi / 180, yg_local)
        xg_local = rot @ xg_local
        zg_local = rot @ zg_local

        return xg_local, yg_local, zg_local

    def _compute_frame_of_section(
        self, index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the local reference frame associated with a particular section.

        (Note that sections and cross-sections are different! Cross-sections, or xsecs, are
        the vertices, and sections are the parts in between. In other words, a wing with N
        cross-sections (xsecs) will always have N-1 sections.)

        Parameters
        ----------
        index : int
            Which section should we get the frame of? If given `i`, this retrieves the frame
            of the section between xsecs `i` and `i+1`.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            A tuple of (xg_local, yg_local, zg_local), where each entry refers to the
            respective (normalized) axis of the local reference frame of the section. Given in
            geometry axes.
        """
        in_front = self._compute_xyz_le_of_WingXSec(index)
        in_back = self._compute_xyz_te_of_WingXSec(index)
        out_front = self._compute_xyz_le_of_WingXSec(index + 1)
        out_back = self._compute_xyz_te_of_WingXSec(index + 1)

        diag1 = out_back - in_front
        diag2 = out_front - in_back
        cross = np.cross(diag1, diag2)

        zg_local = cross / np.linalg.norm(cross)

        quarter_chord_vector = (0.75 * out_front + 0.25 * out_back) - (
            0.75 * in_front + 0.25 * in_back
        )
        quarter_chord_vector[0] = 0

        yg_local = quarter_chord_vector / np.linalg.norm(quarter_chord_vector)

        xg_local = np.cross(yg_local, zg_local)

        return xg_local, yg_local, zg_local


def _simplify(expressions: list) -> list:
    """Expand CasADi expressions to scalar ones, which are simplified. If that is not possible, return them unchanged."""
    symbols = cas.symvar(cas.vertcat(*expressions))
    expand = cas.Function("expand", symbols, expressions)
    try:
        return expand.call([cas.SX.sym("x", *s.shape) for s in symbols])
    except RuntimeError:
        # They contain something that has no such expression, such as an interpolation
        return expressions


def _get_airfoil_of_loft(
    xsec_a: "WingXSec", xsec_b: "WingXSec", span_fraction: float
) -> Airfoil:
    """
    Return the airfoil of the surface between two cross-sections, at a fraction of the span between them.

    The surface is ruled: its points vary linearly along the span. Airfoils are these points divided by the chord,
    so each of the two counts in proportion to its chord.
    """
    airfoil_a, airfoil_b = xsec_a.airfoil, xsec_b.airfoil
    if airfoil_a is airfoil_b or airfoil_a == airfoil_b:
        return airfoil_a

    weight_a = (1 - span_fraction) * xsec_a.chord
    weight_b = span_fraction * xsec_b.chord
    fraction = weight_b / (weight_a + weight_b + 1e-100)
    blend = airfoil_a.blend_with_another_airfoil(
        airfoil=airfoil_b, blend_fraction=fraction
    )
    if type(blend) is Airfoil:
        blend = _AirfoilOfLoft(
            blend.name, blend.coordinates, airfoil_a, airfoil_b, fraction
        )
    return blend


class _AirfoilOfLoft(Airfoil):
    """
    A blend of the coordinates of two airfoils, whose camber and thickness are the same blend of theirs.

    That is so for the blend by an optimization variable, too (see `KulfanAirfoil.blend_with_another_airfoil()`), so
    analyses that use the camber, such as `VortexLatticeMethod`, give the same results with numbers and variables.
    """

    def __init__(self, name, coordinates, airfoil_a, airfoil_b, blend_fraction):
        super().__init__(name=name, coordinates=coordinates)
        self._airfoils = (airfoil_a, airfoil_b)
        self._blend_fraction = blend_fraction

    def _blend_values(self, a, b):
        return a + self._blend_fraction * (b - a)

    def local_camber(self, x_over_c=np.linspace(0, 1, 101)):
        return self._blend_values(*(af.local_camber(x_over_c) for af in self._airfoils))

    def local_thickness(self, x_over_c=np.linspace(0, 1, 101)):
        return self._blend_values(
            *(af.local_thickness(x_over_c) for af in self._airfoils)
        )


def _resample_airfoil(airfoil: Airfoil, n_points_per_side: int = 100) -> Airfoil:
    """
    Return an airfoil with a given number of points, cosine-spaced along each side.

    Unlike `Airfoil.repanel()`, which fits splines to smooth airfoils, this always keeps the edges
    between the points straight.

    Parameters
    ----------
    airfoil : Airfoil
        The airfoil to resample.
    n_points_per_side : int
        Number of points on each of the upper and lower surfaces.

    Returns
    -------
    Airfoil
        The resampled airfoil.
    """
    if isinstance(airfoil, KulfanAirfoil):  # Has no points, and may be symbolic
        return airfoil.repanel(n_points_per_side=n_points_per_side)

    sides = []
    for side in [airfoil.upper_coordinates(), airfoil.lower_coordinates()]:
        lengths = np.linalg.norm(np.diff(side, axis=0), axis=1)
        distances = np.concatenate([[0], np.cumsum(lengths)])
        new_distances = np.cosspace(0, distances[-1], n_points_per_side)
        sides.append(
            np.stack(
                [np.interp(new_distances, distances, side[:, i]) for i in range(2)],
                axis=1,
            )
        )
    # Both sides contain the leading edge
    return Airfoil(
        name=airfoil.name, coordinates=np.concatenate([sides[0], sides[1][1:]])
    )


class WingXSec(AeroSandboxObject):
    """
    A cross-section ("X-section") of a wing: its position, chord, twist, airfoil and control surfaces.
    """

    def __init__(
        self,
        xyz_le: ArrayLike | None = None,
        chord: Scalar = 1.0,
        *,
        twist_deg: Scalar = 0.0,
        airfoil: Airfoil | None = None,
        control_surfaces: list["ControlSurface"] | None = None,
        analysis_specific_options: dict[type, dict[str, Any]] | None = None,
        **deprecated_kwargs,
    ):
        """
        Define a new wing cross-section.

        Parameters
        ----------
        xyz_le : ArrayLike | None
            An array-like that represents the xyz-coordinates of the leading edge of the
            cross-section, in geometry axes.
        chord : Scalar
            Chord of the wing at this cross-section.
        twist_deg : Scalar
            Twist angle, in degrees, as defined about the leading edge.

            The twist axis is computed with the following procedure:

            * The quarter-chord point of this WingXSec and the following one are identified.

            * A line is drawn connecting them, and it is normalized to a unit direction
              vector.

            * That direction vector is projected onto the geometry Y-Z plane.

            * That direction vector is now the twist axis.
        airfoil : Airfoil | None
            Airfoil associated with this cross-section. [aerosandbox.Airfoil]
        control_surfaces : list["ControlSurface"] | None
            A list of control surfaces in the form of ControlSurface objects.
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
            >>>     asb.AVL: dict(
            >>>         cl_alpha_factor=1.0,
            >>>     )
            >>> }

        Notes
        -----
        Control surface definition through WingXSec properties
        (control_surface_is_symmetric, control_surface_hinge_point,
        control_surface_deflection) is deprecated. Control surfaces should be handled
        according to the following protocol:

        1. If control_surfaces is an empty list (default, user does not specify any control
           surfaces), use deprecated WingXSec control surface definition properties. This will
           result in 1 control surface at this xsec.

           Usage example:

           >>> xsecs = asb.WingXSec(
           >>>     chord = 2
           >>> )

        2. If control_surfaces is a list of ControlSurface instances, use ControlSurface
           properties to define control surfaces. This will result in as many control surfaces
           at this xsec as there are entries in the control_surfaces list (an arbitrary
           number >= 1).

           Usage example:

           >>> xsecs = asb.WingXSec(
           >>>     chord = 2,
           >>>     control_surfaces = [
           >>>         ControlSurface(
           >>>             trailing_edge = False
           >>>         )
           >>>     ]
           >>> )

        3. If control_surfaces is None, override deprecated control surface definition
           properties and do not define a control surface at this xsec. This will result in
           0 control surfaces at this xsec.

           Usage example:

           >>> xsecs = asb.WingXSec(
           >>>     chord = 2,
           >>>     control_surfaces = None
           >>> )

        See avl.py for an example of control_surface handling using this protocol.
        """
        ### Set defaults
        if xyz_le is None:
            xyz_le = np.array([0.0, 0.0, 0.0])
        if airfoil is None:
            import warnings

            warnings.warn(
                "An airfoil is not specified for WingXSec. Defaulting to NACA 0012.",
                stacklevel=3,  # Past `renamed_arguments`
            )
            airfoil = Airfoil("naca0012")
        if control_surfaces is None:
            control_surfaces = []
        if analysis_specific_options is None:
            analysis_specific_options = {}

        self.xyz_le = np.array(xyz_le)
        self.chord = chord
        self.twist_deg = twist_deg
        self.airfoil = airfoil
        self.control_surfaces = control_surfaces
        self.analysis_specific_options = analysis_specific_options

        ### Handle deprecated arguments
        if (
            "control_surface_is_symmetric" in deprecated_kwargs
            or "control_surface_hinge_point" in deprecated_kwargs
            or "control_surface_deflection" in deprecated_kwargs
        ):
            import warnings

            warnings.warn(
                "DEPRECATED: Define control surfaces using the `control_surfaces` parameter, which takes in a list of asb.ControlSurface objects.",
                stacklevel=3,  # Past `renamed_arguments`
            )
            control_surface_is_symmetric = deprecated_kwargs.pop(
                "control_surface_is_symmetric", True
            )
            control_surface_hinge_point = deprecated_kwargs.pop(
                "control_surface_hinge_point", 0.75
            )
            control_surface_deflection = deprecated_kwargs.pop(
                "control_surface_deflection", 0
            )

            self.control_surfaces.append(
                ControlSurface(
                    hinge_point=control_surface_hinge_point,
                    symmetric=control_surface_is_symmetric,
                    deflection_deg=control_surface_deflection,
                )
            )

        if deprecated_kwargs:
            raise _unexpected_arguments_error(WingXSec, deprecated_kwargs)

    def __repr__(self) -> str:
        return f"WingXSec (Airfoil: {self.airfoil.name}, chord: {self.chord}, twist_deg: {self.twist_deg})"

    def translate(self, xyz: np.ndarray | Sequence[float]) -> "WingXSec":
        """
        Return a copy of this WingXSec that has been translated by `xyz`.

        Parameters
        ----------
        xyz : np.ndarray | Sequence[float]
            The amount to translate the WingXSec. Given as a 3-element NumPy vector.

        Returns
        -------
        WingXSec
            A new WingXSec object.
        """
        new_xsec = copy.copy(self)
        new_xsec.xyz_le = new_xsec.xyz_le + np.array(xyz)
        # Copies, so that deflecting the control surfaces of one wing leaves the other one as it is
        new_xsec.control_surfaces = [surf.copy() for surf in self.control_surfaces]
        return new_xsec

    def xsec_area(self):
        """
        Compute the WingXSec's cross-sectional (xsec) area.

        Returns
        -------
        Scalar
            The (dimensional) cross-sectional area of the WingXSec.
        """
        return self.airfoil.area() * self.chord**2


class ControlSurface(AeroSandboxObject):
    """
    A control surface on a wing, such as an aileron, an elevator, a rudder, a flap or a slat.

    A control surface is attached to a particular WingXSec via WingXSec's
    `control_surfaces=[]` parameter.
    """

    def __init__(
        self,
        name: str = "Untitled",
        symmetric: bool = True,
        *,
        deflection_deg: float = 0.0,
        hinge_point: float = 0.75,
        trailing_edge: bool = True,
        analysis_specific_options: dict[type, dict[str, Any]] | None = None,
    ):
        """
        Define a new control surface.

        Parameters
        ----------
        name : str
            Name of the control surface [optional]. It can help when debugging to give each
            control surface a sensible name.
        symmetric : bool
            Is the control surface symmetric? If False, control surface is anti-symmetric.
            (e.g., True for flaps, False for ailerons.)
        deflection_deg : float
            Control deflection, in degrees. Downwards-positive.
        hinge_point : float
            The location of the control surface hinge, as a fraction of chord. A float in the
            range of 0 to 1.
        trailing_edge : bool
            Is the control surface on the trailing edge? If False, control surface is on the
            leading edge. (e.g., True for flaps, False for slats.) A positive deflection turns both
            kinds in the same direction, as in AVL: the trailing edge down, or the leading edge up.
            So, a drooped leading edge has a negative deflection. Support is experimental for
            leading-edge control surfaces; be aware that not all modules may treat this
            correctly.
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
        if analysis_specific_options is None:
            analysis_specific_options = {}

        self.name = name
        self.symmetric = symmetric
        self.deflection_deg = deflection_deg
        self.hinge_point = hinge_point
        self.trailing_edge = trailing_edge
        self.analysis_specific_options = analysis_specific_options

    def __repr__(self) -> str:
        keys = [
            "name",
            "symmetric",
            "deflection_deg",
            "hinge_point",
        ]
        if not self.trailing_edge:
            keys += ["trailing_edge"]

        info = ", ".join([f"{k}={self.__dict__[k]}" for k in keys])

        return f"ControlSurface ({info})"


if __name__ == "__main__":
    wing = Wing(
        xsecs=[
            WingXSec(
                xyz_le=[0, 0, 0],
                chord=1,
                airfoil=Airfoil("naca4412"),
                twist_deg=0,
                control_surfaces=[
                    ControlSurface(
                        name="Elevator",
                        trailing_edge=True,
                        hinge_point=0.75,
                        deflection_deg=5,
                    )
                ],
            ),
            WingXSec(
                xyz_le=[0.5, 1, 0],
                chord=0.5,
                airfoil=Airfoil("naca4412"),
                twist_deg=0,
            ),
            WingXSec(
                xyz_le=[0.7, 1, 0.3],
                chord=0.3,
                airfoil=Airfoil("naca0012"),
                twist_deg=0,
            ),
        ]
    ).translate([1, 0, 0])
    # wing.subdivide_sections(5).draw()
