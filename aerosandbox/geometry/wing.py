from aerosandbox._renamed import renamed_arguments
from aerosandbox.common import (
    _are_known_to_be_equal,
    AeroSandboxObject,
    _Default,
    _to_tree,
    _unexpected_arguments_error,
    _user_stacklevel,
)
from typing import Any, Callable, Literal, Mapping, Sequence, TypeAlias, TYPE_CHECKING, get_args
from aerosandbox.geometry.airfoil import Airfoil, KulfanAirfoil
from aerosandbox.geometry.airfoil.airfoil import _blend_name
import numpy as onp
import aerosandbox.numpy as np
import aerosandbox.geometry.mesh_utilities as mesh_utils
from aerosandbox.geometry.mesh_utilities import _MeshMethod
from aerosandbox.geometry._common import (
    _as_points,
    _check_kind,
    nonzero,
    share,
    square_root,
    stack_attribute,
)
from aerosandbox.numpy._dispatch import hold, varies_in_batch
from aerosandbox.geometry._loft import on_curve, on_pieces, blend
from aerosandbox.geometry._signed_distance import _cross
import contextvars
import copy
import functools
import threading
from aerosandbox.numpy.typing import ArrayLike, Scalar, Vectorizable

if TYPE_CHECKING:
    from aerosandbox.weights.mass_properties import MassProperties
    from aerosandbox.geometry.parts import Frame, _Pose
    from aerosandbox.geometry.polygon import Polygon

# The planes, axes and their names that `Wing.span()` measures in
_SpanType: TypeAlias = Literal["xyz", "xy", "XY", "top", "yz", "YZ", "front", "xz", "XZ", "side", "x", "y", "z"]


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

    Between the cross-sections, the surface is straight (`loft="straight"`, the default) or smooth (`loft="smooth"`).

    If the wing is symmetric across the XZ plane, just define the right half and supply
    `symmetric=True` in the constructor.

    The two halves of a symmetric wing whose root lies on the XZ plane meet there without a gap: its skin
    (`mesh_body()`, `volume()`, `signed_distance()`, `Airplane.closed_surface()`) is cut at the root by that plane, each
    point of the root's cross-section moved along the span of the section next to it onto y = 0. This leaves the
    twist of the root as it is (about that span, as the analyses and AVL take it; see `WingXSec.twist_deg`): in the
    plane, the root airfoil is 1 / cos(dihedral) as thick, and with root twist, its chord line is tilted a little more
    in side view. The analyses and the exports use the cross-sections as given.

    A wing may be a part of another (see `frame` and `parts`): it is given in its own axes, and placed in airplane axes
    when an airplane is analyzed.

    If the wing is not symmetric across the XZ plane (e.g., a single vertical stabilizer),
    just define the wing.

    The upper side of the airfoils, the twist (positive nose-up) and the control deflections (positive trailing edge down)
    do not depend on the order of the cross-sections: the wing's axes point the way that it runs from its first
    cross-section to its last, or the opposite way if that is toward -y. So the upper side is up on a wing that runs to
    either side, and on the left of a fin (one with no extent in y), drawn upward or downward. Along the wing, these axes
    turn with its span: where it folds back (as on the upper wing of a box wing, drawn as one wing with the lower one),
    the upper side is on the bottom. A wing whose direction passes through vertical (a fin whose cant passes 90
    degrees) turns over there.
    """

    def __init__(
        self,
        name: str | None = None,
        xsecs: list["WingXSec"] | None = None,
        symmetric: bool | None = None,
        color: str | tuple[float, float, float] | tuple[float, float, float, float] | None = None,
        analysis_specific_options: dict[type | str, dict[str, Any]] | None = None,
        *,
        frame: "Frame | None" = None,
        parts: Sequence | None = None,
        loft: Literal["straight", "smooth"] = "straight",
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
        symmetric : bool | None
            Is the wing symmetric across the XZ plane? None (the default): as its parent part, which is not, at the
            root of an airplane. With True, so are its parts, unless they say otherwise. The attribute is a bool:
            `wing.symmetric` reads False where none was given, and a placed copy (`airplane.wings`) has its own.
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
            >>>     asb.AVL: dict(
            >>>         chordwise_resolution=20,
            >>>     )
            >>> }
        frame : Frame | None
            Where the wing sits in its parent part, or in the airplane: see `asb.Frame`. The cross-sections are given in
            the axes of this frame. None (the default): at the origin of the parent, not turned.
        parts : Sequence | None
            Parts attached to the wing, which follow it: wings, fuselages, propulsors, volumes, and groups.
        loft : Literal["straight", "smooth"]
            The surface between the cross-sections.

            * "straight" (the default): straight lines join the points of neighbouring cross-sections (a ruled
              surface), with a crease at each cross-section.

            * "smooth": the surface runs through every cross-section along cubic curves: a cubic Hermite interpolation
              of the sections, on knots spaced by the distances between the leading edges, whose tangent at a section
              is the mean of the slopes on both sides, each weighted by its squared length (on even spacing, the
              central difference). Its tangent is continuous across
              each section (C1, no crease), and each point depends on the 4 nearest sections. For any spacing, the
              curve leaves the straight line between two sections by less than 0.56 of the range of the values of the
              4 sections around it. A section with `crease=True` makes the intervals next to it straight: at the root
              or the tip, the interval next to it (a straight panel before a blended winglet); inside, a kink between
              two straight intervals. The curves beyond meet a straight interval tangentially. Give a step (two
              sections close together, with different chords or airfoils) `crease=True` on both of its sections, or
              the curves next to it round it off. Two sections at the same place make a flat step, and the curves
              on its sides end there, each in its own direction (by the same formula: no special case). The root of a symmetric wing is an end of the curve, too: the curve is not smoothed across the
              mirror plane, so the two halves can meet at an angle (dihedral), and the interval next to the root still
              curves. At an end, the curve is the parabola through the end and its neighbour, with the tangent there.

              The leading edge and the chord vector (chord and twist as chord * [cos(twist), sin(twist)], in the
              section's axes) follow the curve. Between two sections, the airfoils follow cubic Hermite curves too: at each
              x/c of a side pair, their camber and half thickness times the chord (as a straight loft joins them by
              1 - u and u), with limited tangents: at a section, the loft's own tangent times (4 a b / (a + b)^2)^3 of
              the slopes a and b on both sides, zero where they differ in sign (`_loft.limited_tangents()`), divided
              by the same curve of the chords. So a steady taper (airfoils of 18, 15, 12, 9%) stays steady, a straight
              part stays straight, and the camber and thickness never leave those of the two airfoils at their
              points (so the sides can't cross); the surface is C1 along the span and in the airfoils' numbers (but
              where both slopes are zero, as between equal airfoils of one chord, where no such limit is
              differentiable, but each partial derivative is there and finite). Of Kulfan airfoils (of the same
              exponents and numbers of weights), the curves are those of their parameters (the camber and thickness of
              each pair of weights, the leading edge's weight and the trailing edge's thickness, times the chord), so each
              cross-section is a Kulfan airfoil, for geometry and the analyses alike (its thickness can dip below both
              airfoils' where they differ much: 1.6% at x/c 0.42 between e423 and naca0012). The analyses, meshes, drawings and exports see the
              straight pieces of `subdivide_sections()`, at 4 pieces per interval (4 are within 1e-6 of 16 in the
              drag of `AeroBuildup`); an analysis with a `spanwise_resolution` gets that many per interval of the
              curve, but at least 4: with 2 or 3, it gets 4 per interval, in its own spacing (such as
              `np.cosspace`); with 1, which divides nothing, the 4 evenly spaced pieces themselves. For fewer, use
              `loft="straight"`. `span()`, `area()`, `volume()`, `mean_aerodynamic_chord()` and
              `aerodynamic_center()` integrate along the curve itself, converged to rounding (by Gauss quadrature
              with 16 points per interval), and so does `mass_properties()` for the inside, exactly as `volume()`;
              its skin and line are those of the pieces. `signed_distance()` is exact: in the intervals that curve, for
              the surface the pieces approach (as 1 / n^2 for n pieces), with its cross-sections placed along the
              curve as theirs; in a straight interval (next to a crease), for the ruled surface of `loft="straight"`,
              which its pieces do not approach where the twist or the chord changes along it (by up to about 1e-3
              of the chord). Where the airfoils differ, its cross-sections blend their curves with the shares of the
              pieces' airfoils (the two airfoils and their tangents, each with its share), at the same x/c of each side, as
              everything joins airfoils (see "Between two airfoils" below). Where the surface crosses itself (a bend
              tighter than the airfoil's half thickness), inside and outside are not defined, nor is the sign there.

        Between two airfoils, the surface joins the same x/c of each side (upper and lower, from that side's own
        leading edge, the point of the least x, to its own trailing edge): 30% of the chord of one runs straight (or
        along the curve of a smooth loft) to 30% of the chord of the next, as AVL and XFLR5 interpolate, as spars, hinge
        lines and ribs are drawn, and as Kulfan airfoils and the analyses blend. Each side of an airfoil of coordinates
        is the cubic spline through its points in the angle a with x/c = sin^2(a / 2), from its nose at the least x of
        the parabola through the point of the least x and its neighbors (a cambered nose is between two points),
        broken at a corner drawn into the points (a flap's hinge) where it would go beyond them; a flat plate's or a
        diamond's side is straight between its points; of a Kulfan airfoil, its formula. `volume()`, `mass_properties()`, `section_at()`, the parts of
        `aerosandbox.manufacturing`, `signed_distance()`, `mesh_body()`, `closed_surface()`, the CAD and OpenVSP exports
        and `subdivide_sections()` all have this one surface (see `aerosandbox.geometry._chart`). A side that turns back
        in x, such as a hooked nose or a vertical step, has no x/c: such an airfoil can be lofted with itself (scaled,
        twisted, deflected alike), as the polygon of its points, but joining it to a different airfoil raises a
        `ValueError` that says so; fit it as a Kulfan airfoil (`to_kulfan_airfoil()`).
        """
        ### Set defaults
        if name is None:
            name = "Untitled"
        if xsecs is None:
            xsecs: list["WingXSec"] = []
        if analysis_specific_options is None:
            analysis_specific_options = {}
        _check_kind(xsecs, "xsecs=", WingXSec)

        ### Initialize
        self.name = name
        self.xsecs = xsecs
        self.symmetric = symmetric
        self.color = color
        self.analysis_specific_options = analysis_specific_options
        self.frame = frame
        self.parts: list = list(parts or [])
        if loft not in ("straight", "smooth"):
            raise ValueError(f'`loft` must be "straight" or "smooth", not {loft!r}.')
        self.loft = loft

        ### Handle deprecated parameters
        if "xyz_le" in kwargs:
            import warnings

            warnings.warn(
                "The `xyz_le` argument of `Wing` is deprecated, and works until version 6. Use "
                "`Wing(...).translate(xyz)` instead.",
                DeprecationWarning,
                stacklevel=_user_stacklevel(),
            )
            xyz_le = kwargs.pop("xyz_le")
            self.xsecs = [xsec.translate(xyz_le) for xsec in self.xsecs]

        if kwargs:
            raise _unexpected_arguments_error(Wing, kwargs)

        if len(self.xsecs):
            *others, last = self.xsecs
            names = {surf.name for xsec in others for surf in xsec.control_surfaces}
            without_effect = {s.name for s in last.control_surfaces} - names
            if without_effect:
                import warnings

                warnings.warn(
                    f"Control surfaces extend from their cross-section to the next one. So, these have no effect, since only "
                    f"the last cross-section of the wing '{name}' has them: {sorted(without_effect)}.",
                    stacklevel=_user_stacklevel(),
                )

    # Objects from old files don't have these
    frame = None
    parts = ()
    # Not given (None): as its parent part, which a placement reads (see `parts._place()`); read here, at the root of an
    # airplane: False
    symmetric = _Default(lambda self: False, compared_as_given=True)
    loft = "straight"
    # A placed smooth wing is its straight pieces (see `subdivide_sections()`); this is the smooth wing as placed, for
    # what uses the curve itself, such as `area()`. None for any other wing.
    _curve: "Wing | None" = None
    # The direction of the untwisted chord, in geometry axes, for a wing that a frame turned; None: the x-axis. A
    # placed wing is a rigid copy of the one given: its spans are normal to this, and its twists are about them.
    _x_axis = None
    # The sign of `_span_sign()` of the wing that this one is a placed or deformed copy of; None: from its sections.
    _span_sign_given = None
    # The answer of `_has_two_halves()` that an analysis gives a copy of the wing, for one state of its structure (as
    # `AeroBuildup` blends those of a wing whose end is near the plane of symmetry); None: from its sections.
    _has_two_halves_given: bool | None = None
    # Of a body of `_get_bodies()` from tip to tip: the index of the cross-section where its halves meet; else None.
    _seam: int | None = None
    # Of the pieces of `subdivide_sections()` of a wing whose root may be cut by the plane of symmetry: for a root at
    # its first and at its last cross-section, ((cross-section, fraction, side), ...), by which those cross-sections
    # move by the cut of the root (side -1: mirrored, in the left half of a body of `_get_bodies()`), as the whole's
    # skin does between them (`_skin_frames()`); else None.
    # What files hold of these; see `AeroSandboxObject`
    _private_data = ("_curve", "_x_axis", "_span_sign_given", "_has_two_halves_given", "_seam")

    def _placed(self, pose, mirror: bool, parent) -> list["Wing"]:
        """A copy of the wing in airplane axes (see `aerosandbox.geometry.parts`); its mirror image is `symmetric`."""
        from aerosandbox.geometry.parts import _copy_without_tree, _put

        new = _copy_without_tree(self)
        if pose is not None:
            for xsec, given in zip(
                new.xsecs, self.xsecs
            ):  # From those given: one may be in two places
                _put(xsec, "xyz_le", pose.apply(given.xyz_le))
            if pose.axes is not None:
                x_axis = (
                    np.array([1.0, 0.0, 0.0]) if self._x_axis is None else self._x_axis
                )
                _put(new, "_x_axis", pose.turn(x_axis))
                _put(new, "_span_sign_given", self._span_sign())
        _put(new, "symmetric", mirror)
        if self.loft == "smooth":  # The analyses see its straight pieces
            from aerosandbox.geometry._loft import PIECES

            (pieces,) = self.subdivide_sections(PIECES)._placed(pose, mirror, parent)
            _put(pieces, "_curve", new)
            return [pieces]
        return [new]

    def _frame_on(self, on) -> "_Pose":
        """
        The place and the axes of the wing at `on` (an `asb.On`), in the wing's own axes: x along the twisted chord, z
        normal to the wing, y = z × x. Piecewise linear along the span, so `on.span_fraction` may be a variable.
        """
        from aerosandbox.geometry.parts import _Pose

        if self.loft == "smooth":  # On the straight pieces, which the analyses see
            from aerosandbox.geometry._loft import PIECES

            return self.subdivide_sections(PIECES)._frame_on(on)
        if on.side == "chord":
            z_nondim = 0.0
        else:
            sign = {"camber": 0.0, "upper": 0.5, "lower": -0.5}[on.side]
            z_nondim = np.stack(
                [
                    np.reshape(
                        xsec.airfoil.local_camber(on.x_over_c)
                        + sign * xsec.airfoil.local_thickness(on.x_over_c),
                        (),
                    )
                    for xsec in self.xsecs
                ]
            )
        points = self._compute_points(on.x_over_c, z_nondim)
        directions, _ = self._get_span_directions()
        xyz_le = stack_attribute(self.xsecs, "xyz_le")
        lengths = np.sum((xyz_le[1:] - xyz_le[:-1]) * directions, axis=-1)
        ends = np.cumsum(lengths)
        target = (
            (on.span_fraction * ends[-1])[..., None] if np.ndim(on.span_fraction) else on.span_fraction * ends[-1]
        )
        # How far along each section; the starts are a row for a batch of spans, which a vector of as many sections would
        # multiply as an ambiguous pair, refused by arrays of an optimization
        starts = np.reshape(ends - lengths, (1,) * np.ndim(on.span_fraction) + (-1,))
        weights = np.clip((target - starts) / nonzero(lengths), 0, 1)

        def along(rows):
            return rows[0] + np.sum(
                weights[..., None] * (rows[1:] - rows[:-1]), axis=-2
            )

        # x along the chord line there, which runs straight between those of the cross-sections, as the surface does
        x = along(self._compute_points(1.0) - xyz_le)
        x = x / np.linalg.norm(x, axis=-1, keepdims=True)
        z = along(self._compute_frames()[2])
        z = z - np.sum(z * x, axis=-1, keepdims=True) * x
        z = z / np.linalg.norm(z, axis=-1, keepdims=True)
        return _Pose(along(points), np.stack([x, np.cross(z, x), z], axis=-1))

    def _in_file_axes(self, program: str) -> "Wing":
        """
        This wing as files (AVL, XFLR5, OpenVSP) describe wings: untwisted chords along the x-axis, twisted about the span
        in the YZ plane, with its cross-sections in the order of the y-axes of its frames (from -y to +y, or upward), as
        files take the twist (positive about the axis from each section to the next) and the side of the airfoil that is
        up. A wing that a frame turned gets the twists that turn its chords as they are, exactly if they lie in the
        planes across those spans, as in an all-moving tail. Otherwise this warns how far off they are.
        """
        if self._is_turned_over():
            return self._reversed()._in_file_axes(program)
        if self._x_axis is None:
            return self
        new = self.copy()
        new._x_axis = None
        for xsec in new.xsecs:
            xsec.twist_deg = 0.0
        chords = self._compute_frames()[0]
        spans = new._compute_frames()[1]
        normals = np.cross(np.array([1.0, 0.0, 0.0]), spans)
        twists = np.arctan2d(-np.sum(chords * normals, axis=-1), chords[:, 0])
        for xsec, twist in zip(new.xsecs, twists):
            xsec.twist_deg = twist
        off = np.max(np.abs(np.arcsind(np.get_value(np.sum(chords * spans, axis=-1)))))
        if off > 1e-6:
            import warnings

            warnings.warn(
                f"{program} describes the chords of a wing by twists about its span, but a frame turned those of the wing "
                f"'{self.name}' out of the planes across its span, by up to {off:.3g} degrees. It writes them turned "
                "back into these planes.",
                stacklevel=_user_stacklevel(),
            )
        return new

    def _reversed(self) -> "Wing":
        """
        The same wing, with its cross-sections in the opposite order. A control surface moves to the cross-section where
        its section now starts.
        """
        new = self.copy()
        new.xsecs = new.xsecs[::-1]
        surfaces = [xsec.control_surfaces for xsec in new.xsecs]
        for xsec, surfs in zip(new.xsecs, surfaces[1:] + [[]]):
            xsec.control_surfaces = surfs
        if new._span_sign_given is not None:
            new._span_sign_given = -new._span_sign_given
        return new

    def __repr__(self) -> str:
        n_xsecs = len(self.xsecs)
        given = vars(self).get("symmetric")  # As stored: None follows the parent part
        symmetry_description = (
            "symmetry of its parent" if given is None else "symmetric" if given else "asymmetric"
        )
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
        new_wing = self.copy()
        for xsec in new_wing.xsecs:
            xsec.xyz_le = xsec.xyz_le + np.array(xyz)
        return new_wing

    @renamed_arguments
    def deform(
        self,
        *,
        xyz_displacements: ArrayLike = (0.0, 0.0, 0.0),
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
        xyz_displacements : ArrayLike
            How far the points on the axis move [m], in geometry axes: an array (n_xsecs, 3), one [x, y, z]
            for each cross-section, as points are given everywhere, or one [x, y, z] (3,) for all of
            them. So the last column is the heave, and the first bends the wing aft. (The `displacements`
            of AeroSandbox 4 had the components first: give its transpose.)
        twist_deg : ArrayLike
            The twist that is added to that of the cross-sections, positive nose-up [degrees]. A single
            value, or an array with one value for each cross-section. As in `WingXSec`, it turns the
            wing about the y-axes of its frames, which the deformed wing keeps: so a fin that bends
            sideways past vertical does not turn over.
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
        >>> heave = 0.5 * y_over_b**2
        >>> wing.deform(xyz_displacements=np.stack([0 * heave, 0 * heave, heave], axis=-1), twist_deg=-2 * y_over_b,
        ...             axis_x_over_c=0.35)
        """
        n = len(self.xsecs)

        def at_xsecs(x, name):
            if np.length(x) not in (1, n):
                raise ValueError(
                    f"`{name}` must have one value for each of the wing's {n} cross-sections, or be a "
                    f"single value, but it has {np.length(x)}."
                )
            return x * np.ones(n)

        try:
            # An array, also of a list of tensors or of unknowns; a tensor as one that meets NumPy's arrays below
            xyz_displacements = np.asarray(xyz_displacements)
            shape = tuple(np.shape(xyz_displacements))
        except ValueError:  # NumPy's, for rows of different lengths, as AeroSandbox 4's `[0, 0, heave]`
            shape = None
        if shape not in ((3,), (n, 3)):
            raise ValueError(
                f"`xyz_displacements` must have the shape ({n}, 3), one [x, y, z] for each of the wing's {n} "
                f"cross-sections, or (3,), but it has "
                + ("rows of different lengths" if shape is None else f"the shape {shape}")
                + ". (The `displacements` of AeroSandbox 4 had the components first: stack them as "
                "`np.stack([dx, dy, dz], axis=-1)`.) For a batch of shapes, run a function of one wing with "
                "`torch.vmap()` or `jax.vmap()`."
            )
        displacements = xyz_displacements + np.zeros((n, 3))
        twist_deg = at_xsecs(np.asarray(twist_deg), "twist_deg")

        ### Find the vectors from the axis to the leading edge, before and after
        # The direction of each chord line follows from the twist and from the dihedral of the axis.
        sign = self._span_sign()  # Which a deformation keeps, as for a fin that bends sideways

        def get_vectors_to_leading_edge(points, twist):
            axis = copy.copy(self)
            axis._span_sign_given = sign
            axis.xsecs = [copy.copy(xsec) for xsec in self.xsecs]
            for i, xsec in enumerate(axis.xsecs):
                xsec.xyz_le = points[i]
                xsec.twist_deg = xsec.twist_deg + twist[i]
            return axis._compute_points(-axis_x_over_c) - points

        points = self._compute_points(axis_x_over_c)
        shifts = (
            displacements
            + get_vectors_to_leading_edge(points + displacements, twist_deg)
            - get_vectors_to_leading_edge(points, np.zeros(n))
        )

        new_wing = self.copy()
        new_wing._span_sign_given = sign
        for i, xsec in enumerate(new_wing.xsecs):
            xsec.xyz_le = xsec.xyz_le + shifts[i]
            xsec.twist_deg = xsec.twist_deg + twist_deg[i]
        return new_wing

    @on_curve
    def span(
        self,
        type: _SpanType = "yz",
        include_centerline_distance=False,
        *,
        per_section: bool = False,
    ) -> Vectorizable:
        """
        Compute the span, with options for various ways of measuring this (see `type` argument).

        If the wing is symmetric, both left/right sides are included in order to obtain the full
        span. In the case where the root cross-section is not coincident with the center plane
        (e.g., XZ plane), this function's behavior depends on the `include_centerline_distance`
        argument.

        Parameters
        ----------
        type : Literal["xyz", "xy", "XY", "top", "yz", "YZ", "front", "xz", "XZ", "side", "x", "y", "z"]
            One of the following options, as a string:

            * "xyz": First, computes the quarter-chord point of each WingXSec. Then, connects
              these with straight lines. Then, adds up the lengths of these lines.

            * "xy" (or "XY", "top"): Same as "xyz", except it projects each line segment onto the XY
              plane before adding up the lengths.

            * "yz" (default; or "YZ", "front"): Same as "xyz", except it projects each line segment
              onto the YZ plane (i.e., front view) before adding up the lengths.

            * "xz" (or "XZ", "side"): Same as "xyz", except it projects each line segment onto the XZ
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

            * If True, we compute the y of the leading edge of the WingXSec nearer the centerline
              plane (see the note below), i.e., its distance to the plane (along Y), and add it to the
              span calculation. In other words, the fictitious span connecting the left and right
              inner cross-sections is included (negative where the two halves overlap). An end drawn
              on the plane adds exactly nothing, whatever its twist and dihedral, which swing its
              quarter chord off the plane. (The span itself runs along the quarter chords.)

            * If False, this distance is ignored. In other words, the fictitious span
              connecting the left and right root cross-sections is not included. This is the
              default behavior.

            Note: The gap is a distance of the whole wing from the centerline plane, so it is measured
            at the end nearer the plane, the first WingXSec (i.e., index=0) or the last one (i.e.,
            index=-1), also where the other end is the root of `taper_ratio()` and the other measures
            (a wing drawn from its tip, with a gap at its root). It counts outward, toward the far
            end, and is not the least |y| of the cross-sections: that minimum would have a kink
            where that end crosses the plane in an optimization, where which end is nearer is held.
        per_section : bool
            A boolean. If False, returns the total span. If True, returns an array of spans for
            each of the `n-1` lofted sections (between the `n` wing cross-sections in
            wing.xsec).

        Returns
        -------
        Vectorizable
            The span. If `per_section` is True, returns an array of sectional spans instead.
        """
        # Check inputs
        if include_centerline_distance and per_section:
            raise ValueError(
                "Cannot use `per_section` with `include_centerline_distance`!"
            )

        # Handle overloaded names
        aliases: dict[str, _SpanType] = {"top": "xy", "XY": "xy", "front": "yz", "YZ": "yz", "side": "xz", "XZ": "xz"}
        if type not in (*aliases, "xyz", "xy", "yz", "xz", "x", "y", "z"):
            raise ValueError(f"`type` must be one of {get_args(_SpanType)}, not {type!r}.")
        type = aliases.get(type, type)

        quarter_chords = self._compute_points(0.25)
        vectors = quarter_chords[1:] - quarter_chords[:-1]
        if type == "yz" and self._x_axis is not None:  # Across the turned chord
            vectors = self._project_on_span_plane(vectors)
        else:
            vectors = vectors[:, ["xyz".index(axis) for axis in type]]
        sectional_spans = square_root(np.sum(vectors**2, axis=1))
        sectional_spans = self._integrate_on_curve(sectional_spans, lambda w: 1.0, type)
        if per_section:
            return sectional_spans

        half_span = np.sum(sectional_spans)

        if include_centerline_distance and self.symmetric and len(self.xsecs) > 0:
            half_span = half_span + self._centerline_gap()

        if self.symmetric:
            span = 2 * half_span
        else:
            span = half_span

        return span

    @on_curve
    def area(
        self,
        type: Literal[
            "planform", "wetted", "xy", "XY", "projected", "top", "xz", "XZ", "side", "yz", "YZ"
        ] = "planform",
        include_centerline_distance=False,
        *,
        per_section: bool = False,
    ) -> Vectorizable:
        """
        Compute the wing area, with options for various measurement methods (see `type` argument).

        If the wing is symmetric, both left/right sides are included in order to obtain the full
        area. In the case where the root cross-section is not coincident with the center plane
        (e.g., XZ plane), this function's behavior depends on the `include_centerline_distance`
        argument.

        Parameters
        ----------
        type : Literal["planform", "wetted", "xy", "XY", "projected", "top", "xz", "XZ", "side", "yz", "YZ"]
            One of the following options, as a string:

            * "planform" (default): First, lofts a quadrilateral mean camber surface between
              each WingXSec. Then, computes the area of each of these sectional surfaces. Then,
              sums up all the areas and returns it. When airplane designers refer to "wing
              area" (in the absence of any other qualifiers), this is typically what they mean.

            * "wetted": Computes the actual surface area of the wing that is in contact with
              the air. Will typically be a little more than double the "planform" area above;
              intuitively, this is because it adds both the "top" and "bottom" surface areas.
              Accounts for airfoil thickness/shape effects.

            * "xy" (or "XY", "projected", "top"): Same as "planform", but with the span of each section
              projected onto the XY plane (i.e., top-down view): its extent along y, times its chords, which
              count whole, so twist does not reduce it.
              Note that if you try to use this method with a vertically-oriented wing, like
              most vertical stabilizers, you will get an area near zero.

            * "xz" (or "XZ", "side"): Same as "planform", but with the span of each section projected onto
              the XZ plane: its extent along z, times its chords.
        include_centerline_distance : bool
            A boolean flag that tells the function what to do if the root chord of a symmetric
            wing is not coincident with the centerline plane (i.e., XZ plane). Has no effect if
            the wing is not symmetric, as it then has no fictitious center.

            * If True, we take the WingXSec nearer the centerline plane, and its leading edge's
              distance to it (as in `span()`, whichever end is the root). Then, we imagine that this
              WingXSec is extruded along the Y
              axis to the centerline plane (assuming a straight extrusion to produce a
              rectangular mid-camber surface). In doing so, we use the wing geometric chord as
              the extrusion width. We then add the area of this fictitious surface to the area
              calculation.

            * If False, this function will simply ignore this fictitious wing area. This is
              the default behavior.
        per_section : bool
            A boolean. If False, returns the total area. If True, returns an array of areas for
            each of the `n-1` lofted sections (between the `n` wing cross-sections in
            wing.xsec).

        Returns
        -------
        Vectorizable
            The wing area. If `per_section` is True, returns an array of sectional areas instead.
        """
        # Check inputs
        if include_centerline_distance and per_section:
            raise ValueError(
                "`include_centerline_distance` and `per_section` cannot both be True!"
            )

        if type in ("yz", "YZ"):
            raise ValueError("Area of wing projected to the YZ plane is zero.")
        # The type of span that goes with each type of area
        span_types: dict[str, _SpanType] = {"planform": "yz", "wetted": "yz"}
        span_types |= {"xy": "y", "XY": "y", "projected": "y", "top": "y", "xz": "z", "XZ": "z", "side": "z"}
        if type not in span_types:
            raise ValueError(f"`type` must be one of {tuple(span_types)}, not {type!r}.")

        chords = stack_attribute(self.xsecs, "chord")
        if type == "wetted":
            chords = chords * np.array(
                [xsec.airfoil.perimeter() for xsec in self.xsecs]
            )
        sectional_spans = self.span(type=span_types[type], per_section=True)
        sectional_areas = sectional_spans * (chords[1:] + chords[:-1]) / 2
        sectional_areas = self._integrate_on_curve(
            sectional_areas, lambda w: blend(w, chords), span_types[type]
        )
        if per_section:
            return sectional_areas

        half_area = np.sum(sectional_areas)

        if include_centerline_distance and self.symmetric and len(self.xsecs) > 0:
            half_area = half_area + self.mean_geometric_chord() * self._centerline_gap()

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
        also lie on the centerline, be untwisted, and have symmetric airfoils. An unknown of an optimization counts as
        asymmetric where it could make the wing so.

        Returns
        -------
        bool
            Whether the wing is totally symmetric.
        """
        # Returns a boolean of whether the wing is totally symmetric (i.e.), every xsec has symmetric control surfaces.
        for xsec in self.xsecs:  # To be symmetric, all
            for surf in xsec.control_surfaces:
                if not (surf.symmetric or np.known_value(surf.deflection_deg) == 0):
                    return False

        if not self.symmetric:  # If the wing itself isn't mirrored (e.g., vertical stabilizer), check that it's symmetric
            if self._x_axis is not None and not np.known_value(self._x_axis[1]) == 0:
                return False  # A frame turned its chords out of the XZ plane
            for xsec in self.xsecs:
                if not np.known_value(xsec.xyz_le[1]) == 0:  # On the centerline
                    return False
                if not np.known_value(xsec.twist_deg) == 0:  # Untwisted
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

    @on_curve
    def mean_aerodynamic_chord(self) -> Scalar:
        """
        Compute the length of the mean aerodynamic chord of the wing.

        Uses the generalized methodology described here:
        https://core.ac.uk/download/pdf/79175663.pdf

        Returns
        -------
        float
            The length of the mean aerodynamic chord.
        """
        areas = self.area(per_section=True)
        return np.sum(self._get_sectional_MACs() * areas) / np.sum(areas)

    def _get_sectional_MACs(self) -> np.ndarray:
        """Compute the mean aerodynamic chord of each section [m]."""
        chords = stack_attribute(self.xsecs, "chord")
        a, b = chords[:-1], chords[1:]
        MACs = (2 / 3) * (a**2 + a * b + b**2) / (a + b)
        if self.loft == "straight":
            return MACs
        return self._integrate_on_curve(
            MACs, lambda w: blend(w, chords) ** 2
        ) / self._integrate_on_curve(0 * MACs + 1, lambda w: blend(w, chords))

    def mean_twist_angle_deg(self) -> float:
        """
        Return the mean twist angle (in degrees) of the wing, weighted by area: the integral of chord times twist along
        the span, over that of the chord.

        Between two cross-sections of a straight loft, the surface is ruled, so chord times twist varies linearly
        there (for small twists), and a longer chord counts more: the mean does not change when the wing is
        subdivided.

        Returns
        -------
        float
            Mean twist angle (in degrees).
        """
        twists = stack_attribute(self.xsecs, "twist_deg")
        chords = stack_attribute(self.xsecs, "chord")
        spans = self.span(type="yz", per_section=True)
        moments = spans * (chords[1:] * twists[1:] + chords[:-1] * twists[:-1]) / 2
        moments = self._integrate_on_curve(
            moments, lambda w: blend(w, chords) * blend(w, twists)
        )
        return np.sum(moments) / np.sum(self.area(per_section=True))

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
            for root, tip in self._get_roots_and_tips(self._compute_points(x_nondim))
        ]
        is_oblique = sweeps[0] * sweeps[-1] < 0
        return (sweeps[0] + sweeps[-1]) / 2 + is_oblique * (sweeps[-1] - sweeps[0]) / 2

    def mean_dihedral_angle_deg(self, x_nondim=0.25) -> float:
        """
        Return the mean dihedral angle (in degrees) of the wing, relative to the XY plane.

        Positive dihedral is bending up, negative dihedral is bending down.

        This is purely measured from root to tip, with no consideration for the dihedral of the
        individual cross-sections in between. The root is the first cross-section (see
        `taper_ratio()`), and y counts outward: on a symmetric wing, away from the plane of symmetry on
        the side of its tip (so a twin fin canted inward has more than 90 degrees); on a wing with
        `symmetric=False`, from its root toward its tip (so a left wing has the dihedral of a right one).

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
        halves = self._get_roots_and_tips(self._compute_points(x_nondim))
        if len(halves) == 1:
            ((root, tip),) = halves
            outward = self._side()  # A symmetric wing's: away from the plane of symmetry, on the side of its tip
            if not self.symmetric:  # From the root toward the tip, so that a left wing's dihedral is that of a right one
                outward = hold(
                    lambda y: np.where(y < 0, -1.0, 1.0),
                    tip[1] - root[1],
                    message=f"which way the wing '{self.name}' runs in y from its root, for its dihedral",
                )
            return np.arctan2d(tip[2] - root[2], outward * (tip[1] - root[1]))
        return sum(
            np.arctan2d(tip[2] - root[2], np.fabs(tip[1] - root[1]))
            for root, tip in halves
        ) / len(halves)

    @on_curve
    def aerodynamic_center(
        self, chord_fraction: float = 0.25, *, per_section: bool = False
    ) -> np.ndarray:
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
        per_section : bool
            A boolean. If False, returns the overall aerodynamic center. If True, returns
            an array with a row for the aerodynamic center of each of the `n-1` lofted sections
            (between the `n` wing cross-sections in wing.xsec).

        Returns
        -------
        np.ndarray
            The (x, y, z) coordinates of the aerodynamic center of the wing; for an array of `chord_fraction`, one for
            each, of shape `chord_fraction.shape + (3,)` (or `+ (n-1, 3)`).
        """
        if np.ndim(chord_fraction) > 0:  # A batch: each center is on the line through those at the ends of the chords
            start, end = (self.aerodynamic_center(h, per_section=per_section) for h in (0.0, 1.0))
            return start + np.reshape(chord_fraction, np.shape(chord_fraction) + (1,) * np.ndim(start)) * (end - start)
        xyz_le = stack_attribute(self.xsecs, "xyz_le")
        chords = stack_attribute(self.xsecs, "chord")
        twists = stack_attribute(self.xsecs, "twist_deg")
        a, b = chords[:-1], chords[1:]
        fractions = (a + 2 * b) / (3 * (a + b))  # Where the MAC is along each section
        MAC_le = xyz_le[:-1] + (xyz_le[1:] - xyz_le[:-1]) * fractions[:, None]

        # The MAC has the mean twist of the section. A section without a span has no axis to twist about.
        directions, has_span = self._get_span_directions()
        xg, _ = _twist_axes(
            self._span_sign() * directions,
            (twists[:-1] + twists[1:]) / 2 * has_span,
            self._x_axis,
        )
        sectional_ACs = (
            MAC_le + (chord_fraction * self._get_sectional_MACs())[:, None] * xg
        )
        if self.loft == "smooth":  # The centroid of the points at the chord fraction, by the chord
            points = self._compute_points(chord_fraction)
            sectional_ACs = self._integrate_on_curve(
                sectional_ACs, lambda w: blend(w, chords)[:, None] * blend(w, points)
            ) / self._integrate_on_curve(
                0 * sectional_ACs + 1, lambda w: blend(w, chords)[:, None] * np.ones(3)
            )
        if per_section:
            return sectional_ACs

        areas = self.area(per_section=True)
        aerodynamic_center = areas @ sectional_ACs / np.sum(areas)

        if self.symmetric:
            aerodynamic_center = aerodynamic_center * np.array([1, 0, 1])

        return aerodynamic_center

    def taper_ratio(self) -> float:
        """
        Compute the taper ratio of the Wing.

        Strictly speaking, only valid for trapezoidal wings. The root is the first cross-section, as in
        AeroSandbox 4, AVL and OpenVSP, so draw a wing from its root. The one exception is a symmetric
        wing of which only the last cross-section lies on the plane of symmetry (its y within 0.1% of
        the largest chord), such as one drawn from its tip to a root on y = 0: its root is that last one.
        The same root gives the mean sweep and dihedral, and the loads at the root in
        `get_spanwise_loads()`. If the wing is given from one tip to the other (with
        `symmetric=False`), its root is where it crosses the XZ plane, and this is the mean of both
        halves.

        Returns
        -------
        float
            Taper ratio of the Wing.
        """
        halves = self._get_roots_and_tips(stack_attribute(self.xsecs, "chord"))
        return sum(tip / root for root, tip in halves) / len(halves)

    @on_curve
    def volume(self, *, per_section: bool = False) -> Vectorizable:
        """
        Compute the volume of the Wing.

        Parameters
        ----------
        per_section : bool
            A boolean. If False, returns the total volume. If True, returns an array of volumes
            for each of the `n-1` lofted sections (between the `n` wing cross-sections in
            wing.xsec).

        Returns
        -------
        Vectorizable
            The computed volume, as `mass_properties(density=1).mass`: exactly (to rounding) that of the surface that
            `signed_distance()` describes, the airfoils' curves joined at the same x/c (see "Between two airfoils" in
            `Wing`), by straight lines for a straight loft, and along the curve of a smooth one (see
            `_moments_of_curve()`). `mesh_body()` and `closed_surface()` draw that surface at their own resolution
            (`chordwise_resolution`, `size`), and converge to it: their volumes are 1e-3 to 1e-4 less at their defaults.
            The 4 straight pieces per section of a smooth loft that `mesh_body()` draws have 6e-4 less on a winglet of 4
            cross-sections, and -1.2% to +1.6% on 28 random smooth wings that bend more: the pieces approach the curve
            as 1/n^2 (`subdivide_sections(n)`).
        """
        if len(self.xsecs) < 2:  # No section, no volume (as 4.6)
            return np.zeros(0) if per_section else 0.0
        if self.loft == "smooth":  # On its pieces
            self._check_folds("its volume would be wrong")
        moments = self._moments_of_curve() if self.loft == "smooth" else {}
        sectional_volumes: Any = None
        if len(moments) < len(self.xsecs) - 1:  # Some sections are straight
            directions, _, frames, kept = self._skin_geometry()
            one_airfoil = self._one_airfoil()  # (Its keys once)
            samples, weights = self._outline_samples(one_airfoil)
            chords = stack_attribute(self.xsecs, "chord")
            vectors = _section_vectors(frames, chords) if np.is_number(samples) else None  # For both below
            if self.loft != "smooth":
                dets = vectors[2] if vectors is not None and np.is_number(vectors[2]) else None
                coordinates = self._outline_coordinates(one_airfoil)
                self._check_folds("its volume would be wrong", True, frames, coordinates, directions, kept, dets)
            if vectors is not None:  # From moments of the airfoils, which are numbers: as many terms as sections
                sectional_volumes = _loft_volumes_by_moments(samples, weights, frames, chords, vectors)
            else:  # Formulas of the curves, as of a Kulfan airfoil whose weights are unknowns
                sectional_volumes = _loft_volumes(*self._skin_samples(samples, frames), weights)
        if moments:  # The sections that curve: of the curved surface
            sectional_volumes = np.stack(
                [moments[i][0] if i in moments else sectional_volumes[i] for i in range(len(self.xsecs) - 1)]
            )
        if per_section:
            return sectional_volumes

        volume = np.sum(sectional_volumes)
        return 2 * volume if self.symmetric else volume

    @on_curve
    def mass_properties(
        self,
        density: Scalar = 0.0,
        areal_density: Scalar = 0.0,
        linear_density: Scalar = 0.0,
    ) -> "MassProperties":
        """
        Compute the mass, center of gravity, and inertia of the wing from its shape.

        The mass is the sum of up to three parts, each with a uniform density: a solid inside, a
        skin, and a line along the span (e.g., a spar). The shape is that of the airfoils with their
        chord and twist, with straight lines between the cross-sections, and without deflections of
        the control surfaces. If the wing is symmetric, both sides are included. For a smooth loft, the inside is
        that of its curved surface, as in `volume()` and `signed_distance()` (to rounding), and the skin and the line
        are those of its straight pieces (4 per section, as `mesh_body()` draws them).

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
        geometry = self._skin_geometry()  # For the skin and the center line
        analysis_frames, coordinates = geometry[1], self._outline_coordinates()
        points, frames = self._skin_outlines(coordinates=coordinates, geometry=geometry)
        from aerosandbox.weights.mass_properties_of_shapes import (
            _mass_properties_from_moments,
            _mass_properties_of_loft,
            _with_mirror_image,
        )

        moments = self._moments_of_curve() if self.loft == "smooth" else {}
        if moments:  # The inside, of the curved surface where it curves; the skin and the line, of the pieces
            from aerosandbox.geometry._loft import PIECES

            parts = []
            if not (np.is_number(density) and np.all(density == 0)):
                parts.append(_mass_properties_from_moments(
                    [density * sum(m[k] for m in moments.values()) for k in range(10)], self.xsecs[0].xyz_le
                ))
                ### The straight sections, in runs, as a straight loft (not steps alone, which have no volume)
                runs, run = [], []
                for i in range(len(self.xsecs) - 1):
                    if i in moments:
                        runs, run = runs + [run], []
                    else:
                        run.append(i)
                samples, weights = self._outline_samples()
                for run in runs + [run]:
                    if any(self._section_has_span(i) for i in run):
                        run_xsecs = slice(run[0], run[-1] + 2)
                        center_line = list(self._compute_points(0.25)[run_xsecs])
                        parts.append(_mass_properties_of_loft(
                            outlines=[points[:, i] for i in range(run[0], run[-1] + 2)],
                            center_line=center_line,
                            density=density, areal_density=0.0, linear_density=0.0, name=f"Wing '{self.name}'",
                            volume_moments=self._volume_moments(
                                samples[run_xsecs], weights, tuple(f[run_xsecs] for f in frames), center_line[0], run_xsecs
                            ),
                        ))
                mass_props = sum(parts[1:], parts[0])
                parts = [_with_mirror_image(mass_props) if self.symmetric else mass_props]
            if not parts or not all(np.is_number(x) and np.all(x == 0) for x in (areal_density, linear_density)):
                parts.append(self.subdivide_sections(PIECES).mass_properties(
                    density=0.0, areal_density=areal_density, linear_density=linear_density
                ))
            return sum(parts[1:], parts[0])

        # As `_compute_points(0.25)`, in the frames above
        center_line = self._skin_points(0.25, 0, (stack_attribute(self.xsecs, "xyz_le"), *analysis_frames))
        mass_props = _mass_properties_of_loft(
            outlines=[points[:, i] for i in range(len(self.xsecs))],
            center_line=center_line,
            density=density,
            areal_density=areal_density,
            linear_density=linear_density,
            name=f"Wing '{self.name}'",
            volume_moments=None if np.is_number(density) and np.all(density == 0) else self._volume_moments(
                *self._outline_samples(), frames, center_line[0]
            ),
        )

        return _with_mirror_image(mass_props) if self.symmetric else mass_props

    def signed_distance(
        self, points: ArrayLike, *, split_ends: bool = False
    ) -> np.ndarray:
        """
        Return how far points are from the surface: positive outside of the wing, and negative inside.

        This is for the shape without control deflections. See `Airplane.signed_distance()` for how to use it, and how
        accurate it is.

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
            distance itself. A symmetric wing whose root is at y = 0 has no root face (its halves meet there): its
            column of the root's plane repeats the side wall's distance instead.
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

        if self._curve is not None:  # The pieces of a placed smooth wing: the distance to its curve
            return self._curve.signed_distance(points, split_ends=split_ends)
        if np.get_value(self._root_is_last()) == 1:  # From the root, which meets the mirror image
            return self._reversed().signed_distance(points, split_ends=split_ends)
        self._check_folds(
            "the sign of its signed distances is undefined inside the fold (the distances are those to its surface)",
            error=False,
        )

        def dot(a, b):
            return np.sum(a * b, axis=-1)

        from aerosandbox.geometry._signed_distance import (
            _Curve,
            _curve_coefficients,
            _Loft,
            _Airfoils,
            signed_distance_to_loft,
        )

        points = _as_points(points)
        if self.symmetric:  # The other half is the mirror image
            points = np.stack(
                [points[..., 0], self._side() * np.abs(points[..., 1]), points[..., 2]], axis=-1
            )
        chords = stack_attribute(self.xsecs, "chord")[:, None]
        xyz_le = stack_attribute(self.xsecs, "xyz_le")
        has_span = self._get_span_directions()[1]
        loft_curve = self._curve_of_loft()
        curve, tangents = None, []
        if loft_curve is None or not any(c and h for c, h in zip(loft_curve[1], has_span)):
            xg, yg, zg = self._compute_frames()
        else:
            curved, (xg, yg, zg) = self._frames_of_curve()  # They follow the curve of the leading edges
            x_axis = np.array([1.0, 0, 0]) if self._x_axis is None else self._x_axis
            ### The chord vectors in the frames' own terms, as the pieces turn them: xg = cos x - sin (x cross yg)
            cosines = np.sum(xg * x_axis, axis=1, keepdims=True)
            sines = -np.sum(xg * np.cross(0 * yg + x_axis, yg), axis=1, keepdims=True)
            airfoils = [xsec.airfoil for xsec in self.xsecs]
            shared = all(_are_known_to_be_equal(airfoils[0], a) for a in airfoils[1:])
            ### The 4 shapes of each curved section (`_curve_shapes()`): the rows of their data, of the cross-sections'
            ### and then of the tangents', and their omegas and sigmas
            table = {} if shared else self._curve_shape_table()[0]
            n_xsecs, tangents, slots, factors = len(self.xsecs), [], [], []
            for i in range(len(curved)):
                if shared or not curved[i]:
                    slots.append([i, i, i + 1, i + 1])
                    factors.append([0.0] * 8)
                    continue
                items, omegas, sigmas = table[i]
                row = []
                for s in items:
                    if isinstance(s, _Tangent):
                        row.append(n_xsecs + len(tangents))
                        tangents.append(s.chart)
                    else:
                        row.append(s)
                slots.append(row)
                factors.append([*omegas, *sigmas])
            coefficients = np.concatenate(
                [_curve_coefficients(*loft_curve, len(curved)),
                 np.stack([np.stack([np.array(x, float) if onp.isscalar(x) else x for x in row]) for row in factors])],
                axis=1,
            )
            curve = _Curve(
                "wing",
                curved,
                coefficients,
                np.concatenate(
                    [xyz_le, chords * cosines, chords * sines, chords, 0 * chords + x_axis, 0 * chords + self._span_sign()],
                    axis=1,
                ),
                shared=shared,
            )
            curve.shape_slots = onp.array(slots)
        charts = self._charts()
        tangent_charts = tangents
        curves = _Airfoils([xsec.airfoil for xsec in self.xsecs] + [None] * len(tangent_charts), charts + tangent_charts)
        if tangent_charts:  # Their data, apart from those of the cross-sections
            assert curve is not None
            curve.tangent_data = curves.data[len(self.xsecs) :]
            curve.tangent_charts = tangent_charts
            curves.data = curves.data[: len(self.xsecs)]
        skin = self._skin_frames((xg, yg, zg))  # Cut at the root (see there)
        if curve is not None and curve.curved[np.flatnonzero(has_span)[0]] and self._root_cut() is not None:
            ### A curved interval at the root is cut, too, by (1 - t) times its root's cut (see `_curve_frames()`)
            cuts = [xyz_le - skin[0], (xg - skin[1]) * chords, (zg - skin[3]) * chords]
            curve.coefficients = np.concatenate([curve.coefficients, *(c[:-1] for c in cuts)], axis=1)
        xyz_le, xg, yg, zg = skin
        loft = _Loft(
            origins=xyz_le,
            u_axes=xg * chords,
            v_axes=zg * chords,
            normals=yg,
            curves=curves,
            has_length=has_span,
            is_open=bool(self.symmetric) & (xyz_le[0, 1] == 0),
            curve=curve,
        )
        return signed_distance_to_loft(points, loft, split_ends)

    def _batch_shape(self) -> tuple:
        """The batch axes of the numbers of the cross-sections and of their Kulfan airfoils' weights, () for one wing."""
        shapes = []
        for xsec in self.xsecs:
            shapes += [np.shape(xsec.chord), np.shape(xsec.twist_deg), np.shape(xsec.xyz_le)[:-1]]
            airfoil = xsec.airfoil
            if isinstance(airfoil, KulfanAirfoil):
                shapes += [np.shape(w)[:-1] for w in (airfoil.upper_weights, airfoil.lower_weights) if w is not None]
                shapes += [np.shape(airfoil.leading_edge_weight), np.shape(airfoil.TE_thickness)]
        return next((shape for shape in shapes if shape), ())

    def section_at(
        self,
        span_fraction: float = 0.5,
        plane: tuple[ArrayLike, ArrayLike] | None = None,
    ) -> tuple["Polygon", "Frame"]:
        """
        Return the exact cross-section of the wing's surface at a station along its span: for a rib, a template or a
        check of a CAD model.

        The surface is that of `volume()`, `signed_distance()` and the parts of `aerosandbox.manufacturing` (its ribs,
        skins and jigs): the airfoils' curves joined at the same x/c (see "Between two airfoils" in `Wing`), on straight
        rulings between the cross-sections for `loft="straight"`, and on the smooth loft's curves for `loft="smooth"`
        (see `aerosandbox.geometry._loft`), cut at the root of a symmetric wing by its plane of symmetry. The section is
        the polygon of its points at the airfoils' own points (of different airfoils, at the union of their x/c, where
        each airfoil keeps its own points): each lies on the ruling (or the curve) of one x/c of the airfoils, in their
        order (from the trailing edge over the upper side), exactly to rounding. Between them, the surface curves away
        from the polygon by the airfoil's chord error (0.11 mm at the nose of sd7037, of 61 points, at a 0.15 m chord).
        It is the shape without control deflections: across a control
        surface, the section is that of the undeflected wing, which has no hinge line.

        Parameters
        ----------
        span_fraction : float
            Where along the span, from 0 at the first cross-section to 1 at the last, by span along the wing, as
            `span()` measures it (along the quarter-chord line, in the YZ plane; along the curve of a smooth loft). So
            0.5 is half the span of one half of a symmetric wing, and a cross-section that ends a fraction f of the span
            is at f. At a step (two cross-sections at one station), the section is the one of the outer side. The
            section lies in the plane of the cross-section there, interpolated along the rulings (or the curves): at
            a cross-section, its own plane. As `span()` runs along the quarter chords of the cross-sections' own frames, the
            pieces of `subdivide_sections()` beside a kink put a fraction a little elsewhere than the whole does (1.7e-4 m
            on a wing of 0.9 m with a kink of 20 degrees); `plane` cuts the skin itself. Has no effect with `plane`.
        plane : tuple[ArrayLike, ArrayLike] | None
            Instead, cut the wing by this plane, (a point on it, its normal) in geometry axes: each ruling (or curve) is
            cut where it meets the plane, for ribs parallel to the flight direction, such as `([0, 0.3, 0], [0, 1,
            0])`. Each ruling must meet the plane once (else a `ValueError`); for a symmetric wing, the half given.

        Returns
        -------
        tuple[Polygon, Frame]
            The section, as a `Polygon` of its points [m] in its own plane, and that plane as a `Frame` (in geometry
            axes): a point (u, v) of the polygon is at `xyz + R @ [u, 0, v]`, with R the frame's turn. Its origin is
            the leading edge of the section (the point of the airfoils with the least x/c), its x-axis along the chord line there, its y-axis normal to the plane,
            toward the wing's span (as the cross-sections' own frames), and its z-axis up from the chord.

        Raises
        ------
        TypeError
            For unknowns of an `Opti`, tensors, arrays of JAX, and batches: it needs numbers of one wing, such as
            `sol(wing)` after a solve (the error of `aerosandbox.geometry._common.numbers_only()`).
        """
        from aerosandbox.geometry._loft import PIECES, weights
        from aerosandbox.geometry._common import numbers_only
        from aerosandbox.geometry.parts import Frame
        from aerosandbox.geometry.polygon import Polygon

        if np.ndim(span_fraction) != 0:
            raise TypeError(
                f"`Wing.section_at()` cuts one section: `span_fraction` must be one number, not an array of shape "
                f"{np.shape(span_fraction)}. For several, call it for each."
            )
        if self._curve is not None:  # The pieces of a placed smooth wing: the section of its curve
            return self._curve.section_at(span_fraction, plane)
        numbers_only([self, span_fraction, plane], "`Wing.section_at()`", self._batch_shape())
        if len(self.xsecs) < 2:
            raise ValueError(f"The wing '{self.name}' needs at least two cross-sections for a section.")
        n_sections = len(self.xsecs) - 1
        directions, has_span = self._get_span_directions()
        loft_curve = self._curve_of_loft()
        curved = [False] * n_sections
        if loft_curve is not None:
            curved, frames = self._frames_of_curve((directions, has_span))
        else:
            frames = self._compute_frames(span_directions=(directions, has_span))
        xg, yg, _ = frames
        skin = self._skin_frames(frames, span_directions=(directions, has_span))
        chords = stack_attribute(self.xsecs, "chord")
        coordinates = self._outline_coordinates()
        table, charts, _ = self._curve_shape_table() if loft_curve is not None else ({}, None, None)
        x, z = (np.stack([c[:, k] for c in coordinates], axis=1) for k in (0, 1))
        points = self._skin_points(x, z, skin)  # (point, xsec, xyz)
        xyz_le = stack_attribute(self.xsecs, "xyz_le")

        def on_curve(i: int, t: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
            """The points (t, point, xyz) of curved section i at the fractions t, and the chord axes U and V (t, xyz)
            there, as `_moments_of_curve()` describes the cross-sections of the curve."""
            assert loft_curve is not None
            h2, bends = loft_curve
            w0, w1 = weights(h2, bends, i, t), weights(h2, bends, i, t, derivative=1)
            x_axis = onp.array([1.0, 0, 0]) if self._x_axis is None else self._x_axis
            cosines = np.sum(xg * x_axis, axis=1)
            sines = -np.sum(xg * np.cross(0 * yg + x_axis, yg), axis=1)
            origin = blend(w0, xyz_le)
            tangent = blend(w1, xyz_le)
            tangent = tangent - np.sum(tangent * x_axis, axis=-1, keepdims=True) * x_axis
            span = self._span_sign() * tangent / np.linalg.norm(tangent, axis=-1, keepdims=True)
            normal = np.cross(0 * span + x_axis, span)
            cx, cz = (blend(w0, chords * f)[:, None] for f in (cosines, sines))
            u_axis, v_axis = cx * x_axis - cz * normal, cx * normal + cz * x_axis
            ### The section at the root, as `_moments_of_curve()` cuts it: the last, for a wing given from the tip
            root_cut = self._root_cut((directions, has_span))
            root_last = root_cut is not None and self._seam is None and root_cut[1] == len(self.xsecs) - 1
            first = int(onp.flatnonzero(has_span)[-1 if root_last else 0])
            end = first + 1 if root_last else first  # Its cross-section at the root
            if i == first and root_cut is not None:
                if root_last:
                    fraction = np.where(t > 1 - 1 / PIECES, 1 - PIECES * (1 - t), 0.0)[:, None]
                else:
                    fraction = np.where(t < 1 / PIECES, 1 - PIECES * t, 0.0)[:, None]
                origin = origin - fraction * (xyz_le[end] - skin[0][end])
                u_axis = u_axis - fraction * (xg[end] - skin[1][end]) * chords[end]
                v_axis = v_axis - fraction * (frames[2][end] - skin[3][end]) * chords[end]
            ### The outlines of its 4 shapes (the airfoils and their tangents, `_curve_shapes()`) times their shares, as
            ### `_get_airfoil_of_curve()` and `_moments_of_curve()` have them
            items, omegas, sigmas = table[i]
            f = _curve_shares(omegas, sigmas, t)
            outline: Any = 0.0
            for s, share_k in zip(items, f):
                if isinstance(s, _Tangent):
                    from aerosandbox.geometry._chart import has_nose, outline as outline_of, union_knots

                    assert charts is not None
                    shape = outline_of(s.chart, union_knots(charts, 0), union_knots(charts, 1), has_nose(charts))
                else:
                    shape = coordinates[s]
                outline = outline + np.reshape(share_k, (-1, 1, 1)) * shape
            cut = origin[:, None] + outline[..., :1] * u_axis[:, None] + outline[..., 1:] * v_axis[:, None]
            return cut, u_axis, v_axis

        def at(i: int, t: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
            """`on_curve()` for any section i: on its rulings if it is straight."""
            if curved[i]:
                return on_curve(i, t)
            share = t[:, None]
            u_axes, v_axes = skin[1] * chords[:, None], skin[3] * chords[:, None]
            return (
                (1 - share[:, None]) * points[None, :, i] + share[:, None] * points[None, :, i + 1],
                (1 - share) * u_axes[i] + share * u_axes[i + 1],
                (1 - share) * v_axes[i] + share * v_axes[i + 1],
            )

        n_points = len(points)
        if plane is None:
            if not 0 <= span_fraction <= 1:
                raise ValueError(f"`span_fraction` must be from 0 to 1, not {span_fraction}.")
            spans = onp.asarray(self.span(per_section=True), dtype=float)
            target = span_fraction * onp.sum(spans)
            starts = onp.concatenate([[0.0], onp.cumsum(spans)])
            i = int(onp.clip(onp.searchsorted(starts, target, side="right") - 1, 0, n_sections - 1))
            while spans[i] == 0 and i > 0:  # At the tip, after a step
                i -= 1
            left = (target - starts[i]) / spans[i]
            if curved[i]:  # Where the span along the curve is the target
                from scipy.optimize import brentq

                from aerosandbox.geometry._loft import GAUSS_NODES, GAUSS_WEIGHTS

                assert loft_curve is not None
                quarter_chords = self._compute_points(0.25)

                def span_to(t: float) -> float:
                    slopes = blend(weights(*loft_curve, i, t * GAUSS_NODES, derivative=True), quarter_chords)
                    slopes = self._project_on_span_plane(slopes)
                    return float(t * onp.sum(GAUSS_WEIGHTS * onp.linalg.norm(slopes, axis=-1)))

                left = 0.0 if left <= 0 else 1.0 if left >= 1 else brentq(lambda t: span_to(t) - left * spans[i], 0, 1)
            station = onp.array([min(max(left, 0.0), 1.0)])
            cut, u_axis, v_axis = at(i, station)
            if not onp.any(u_axis[0]):  # At a cross-section of no chord (a pointed tip): its own plane
                k = i + int(station[0] > 0.5)
                u_axis, v_axis = skin[1][k : k + 1], skin[3][k : k + 1]
            normal = onp.cross(v_axis[0], u_axis[0])
            normal = normal / onp.linalg.norm(normal)
            if not curved[i]:  # Where each ruling meets that plane: at the station, if the airfoils are the same
                origin = cut[0, onp.argmin(x[:, i])]
                a, b = ((points[:, k] - origin) @ normal for k in (i, i + 1))
                fractions = onp.where(a == b, station[0], a / onp.where(a == b, 1, a - b))
                cut = (1 - fractions[:, None]) * points[:, i] + fractions[:, None] * points[:, i + 1]
            else:
                cut = cut[0]
            chord_line = u_axis[0]
        else:
            origin, normal = (onp.asarray(v, dtype=float).reshape(3) for v in plane)
            normal = normal / onp.linalg.norm(normal)
            samples = onp.linspace(0, 1, 17)
            on_plane = 1e-12 * float(onp.max(onp.abs(chords)))
            hits: dict[tuple, tuple] = {}  # For each ruling and where: (ruling, section, fraction from, fraction to)
            for i in range(n_sections):
                ts = samples if curved[i] else samples[[0, -1]]
                distances = (at(i, ts)[0] - origin) @ normal  # (t, point)
                distances = onp.where(onp.abs(distances) < on_plane, 0.0, distances)  # On the plane, to rounding
                for k, m in zip(*onp.nonzero(distances[:-1] * distances[1:] <= 0)):
                    # A cut at a point between two pieces (a cross-section) once: by where it is along the ruling
                    on = [i + ts[j] for j in (k, k + 1) if distances[j, m] == 0]
                    hits.setdefault((m, on[0] if on else (i, k)), (m, i, ts[k], ts[k + 1]))
            found = sorted(hits.values())
            rulings = [f[0] for f in found]
            if sorted(set(rulings)) != list(range(n_points)) or len(rulings) != n_points:
                missed = n_points - len(set(rulings))
                raise ValueError(
                    f"The plane must cut each ruling of the wing '{self.name}' once, but it misses {missed} of "
                    f"{n_points} and cuts {len(rulings) - len(set(rulings))} more than once."
                )
            section = onp.array([f[1] for f in found])
            low, high = (onp.array([f[k] for f in found], dtype=float) for k in (2, 3))
            cut, u_axes = onp.zeros((n_points, 3)), onp.zeros((n_points, 3))
            index = onp.arange(n_points)
            for i in set(section.tolist()):
                mine = section == i
                if curved[i]:  # By bisection, to rounding
                    lo, hi, own = low[mine], high[mine], (onp.arange(mine.sum()), index[mine])

                    def distance(t: onp.ndarray) -> onp.ndarray:  # Of each ruling's own point at its own t
                        return (at(i, t)[0][own] - origin) @ normal

                    rising = distance(lo) <= distance(hi)  # (Either end may be on the plane)
                    for _ in range(60):
                        middle = (lo + hi) / 2
                        same = onp.where(rising, distance(middle) <= 0, distance(middle) >= 0)
                        lo, hi = onp.where(same, middle, lo), onp.where(same, hi, middle)
                    fractions = (lo + hi) / 2
                    values, u_axis, _ = at(i, fractions)
                    cut[mine] = values[own]
                else:
                    a, b = ((points[mine, k] - origin) @ normal for k in (i, i + 1))
                    fractions = a / onp.where(a == b, 1, a - b)
                    cut[mine] = (1 - fractions[:, None]) * points[mine, i] + fractions[:, None] * points[mine, i + 1]
                    u_axis = at(i, fractions)[1]
                u_axes[mine] = u_axis
            if onp.dot(normal, yg[section[0]]) < 0:  # Toward the wing's span
                normal = -normal
            chord_line = u_axes[onp.argmin(x[:, 0])]
        ### The section's own axes, and its points in them
        leading_edge = cut[onp.argmin(x[:, 0])]
        x_axis = chord_line - (chord_line @ normal) * normal
        x_axis = x_axis / onp.linalg.norm(x_axis)
        z_axis = onp.cross(x_axis, normal)
        relative = cut - leading_edge
        polygon = Polygon(onp.stack([relative @ x_axis, relative @ z_axis], axis=1))
        from scipy.spatial.transform import Rotation

        turn = Rotation.from_matrix(onp.stack([x_axis, normal, z_axis], axis=1)).as_rotvec()
        angle = float(onp.linalg.norm(turn))
        xyz = tuple(float(c) for c in leading_edge)
        if angle == 0:
            return polygon, Frame(xyz=xyz)
        return polygon, Frame(xyz=xyz, axis=tuple(float(c) for c in turn / angle), angle_deg=float(onp.degrees(angle)))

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

    def _check_control_surface_names(self, names) -> None:
        """Raise a `ValueError` for names of control surfaces that the wing does not have, which lists those it has."""
        known = self.get_control_surface_names()
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ValueError(
                f"The wing '{self.name}' has no control surface with the name {', '.join(repr(n) for n in unknown)}. "
                f"It has: {', '.join(repr(n) for n in known) or 'none'}."
            )

    @renamed_arguments
    def set_control_surface_deflections(
        self,
        *,
        deflections_deg: Mapping[str, Vectorizable],
    ) -> None:
        """
        Set the deflection of all control surfaces on this wing, based on the provided mapping.

        Parameters
        ----------
        deflections_deg : Mapping[str, Vectorizable]
            A dictionary mapping control surface names to their deflection angles, in degrees.

            Note: control surface names are set in the asb.ControlSurface constructor.

        Returns
        -------
        None
            Modifies the control surfaces in-place. A name that no control surface of the wing has raises a
            `ValueError`, which lists the names it has.
        """
        self._check_control_surface_names(deflections_deg)
        for xsec in self.xsecs:
            for control_surface in xsec.control_surfaces:
                if control_surface.name in deflections_deg.keys():
                    control_surface.deflection_deg = deflections_deg[
                        control_surface.name
                    ]

    @on_pieces
    def control_surface_area(
        self,
        by_name: str | None = None,
        type: Literal["planform", "wetted", "xy", "XY", "projected", "top", "xz", "XZ", "side"] = "planform",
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

            Note: control surface names are set in the asb.ControlSurface constructor. A name that
            no control surface of the wing has raises a `ValueError`, which lists the names it has.
        type : Literal["planform", "wetted", "xy", "XY", "projected", "top", "xz", "XZ", "side"]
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

            * "xy" (or "XY", "projected", "top"): Same as "planform", but with the span of each section
              projected onto the XY plane (i.e., top-down view): its extent along y, times its chords, which
              count whole, so twist does not reduce it.
              Note that if you try to use this method with a vertically-oriented wing, like
              most vertical stabilizers, you will get an area near zero.

            * "xz" (or "XZ", "side"): Same as "planform", but with the span of each section projected onto
              the XZ plane: its extent along z, times its chords.

        Returns
        -------
        float
            The total control surface area.
        """
        if by_name is not None:
            self._check_control_surface_names([by_name])
        sectional_areas = self.area(
            type=type, include_centerline_distance=False, per_section=True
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

    @on_pieces
    def mesh_body(
        self,
        method: _MeshMethod = "quad",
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
            array of `n` points between `a` and `b`. [function] It spaces the x/c of each side (from its own leading
            edge to its own trailing edge), the same on every airfoil, so that the points of neighbouring cross-sections
            join at the same x/c (np.cosspace: evenly in the angle a of x/c = sin^2(a / 2), dense at the nose). (Before
            5.0, it spaced the length along each side.)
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
        if method not in ("quad", "tri"):
            raise ValueError(f'`method` must be "quad" or "tri", not {method!r}.')

        from aerosandbox.geometry._chart import spaced

        # Each airfoil at the same x/c
        airfoil_nondim_coordinates = np.stack(
            spaced(self._charts(), chordwise_resolution + 1, chordwise_spacing_function_per_side)
        )

        directions = self._get_span_directions()
        frames = self._skin_frames(span_directions=directions)
        points = self._skin_points(
            airfoil_nondim_coordinates[:, :, 0].T, airfoil_nondim_coordinates[:, :, 1].T, frames
        )
        self._check_folds("its mesh and drawings show a skin that crosses itself", False, frames, None, directions)
        num_i = len(self.xsecs) - 1
        num_j = len(points) - 1
        points = np.reshape(points, (-1, 3))

        face_list = []

        def index_of(iloc, jloc):
            return iloc + jloc * (num_i + 1)

        # Where the sections run from +y to -y (or down), the faces are those of the mirror image, mirrored back
        reverse = slice(None, None, -1 if self._is_turned_over() else 1)

        def add_face(*indices):
            entry = list(indices)
            if method == "quad":
                face_list.append(entry[reverse])
            elif method == "tri":
                face_list.append([entry[0], entry[1], entry[3]][reverse])
                face_list.append([entry[1], entry[2], entry[3]][reverse])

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

        faces = np.array(face_list)

        if mesh_symmetric and self.symmetric:
            flipped_points = np.multiply(points, np.array([[1, -1, 1]]))

            # Mirroring turns the faces inside out, so the order of their vertices is reversed.
            points, faces = mesh_utils.stack_meshes(
                (points, faces), (flipped_points, faces[:, ::-1])
            )

        return points, faces

    @on_pieces
    def mesh_thin_surface(
        self,
        method: _MeshMethod = "tri",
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
        if method not in ("quad", "tri"):
            raise ValueError(f'`method` must be "quad" or "tri", not {method!r}.')
        if len(self.xsecs) == 0:
            raise ValueError(f"Wing '{self.name}' has no cross-sections.")

        x_nondim = chordwise_spacing_function(0, 1, chordwise_resolution + 1)
        z_nondim = 0
        if add_camber:
            z_nondim = np.stack(
                [xsec.airfoil.local_camber(x_nondim) for xsec in self.xsecs], axis=1
            )
        points = self._compute_points(
            x_nondim[:, None] * np.ones(len(self.xsecs)), z_nondim
        )
        points = np.reshape(points, (-1, 3))

        faces = []

        num_i = len(self.xsecs)  # spanwise
        num_j = chordwise_resolution + 1

        def index_of(iloc, jloc):
            return iloc + jloc * num_i

        # Where the sections run from +y to -y (or down), the faces are those of the mirror image, mirrored back
        reverse = slice(None, None, -1 if self._is_turned_over() else 1)

        def add_face(*indices):
            entry = list(indices)
            if method == "quad":
                faces.append(entry[reverse])
            elif method == "tri":
                faces.append([entry[0], entry[1], entry[3]][reverse])
                faces.append([entry[1], entry[2], entry[3]][reverse])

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

        return points, np.array(faces)

    @on_pieces
    def mesh_line(
        self,
        x_nondim: ArrayLike = 0.25,
        z_nondim: ArrayLike = 0,
        add_camber: bool = True,
    ) -> list[np.ndarray]:
        """
        Mesh a line that goes through each of the WingXSec objects in this wing.

        Parameters
        ----------
        x_nondim : ArrayLike
            The nondimensional (chord-normalized) x-coordinate that the line should go through.
            Can either be a single value used at all cross-sections, or can be an iterable of
            values to be used at the respective cross-sections.
        z_nondim : ArrayLike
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
        for name, value in {"x_nondim": x_nondim, "z_nondim": z_nondim}.items():
            if np.ndim(value) > 0 and np.length(value) != len(self.xsecs):
                raise ValueError(
                    f"If `{name}` is an iterable, it should be the same length as `Wing.xsecs` ({len(self.xsecs)})."
                )

        x_nondim = np.array(x_nondim) * np.ones(len(self.xsecs))
        z_nondim = np.array(z_nondim)
        if add_camber:
            z_nondim = z_nondim + np.array(
                [
                    xsec.airfoil.local_camber(x_over_c=x)
                    for xsec, x in zip(self.xsecs, x_nondim)
                ]
            )
        return list(self._compute_points(x_nondim, z_nondim))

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
        (xsecs) as needed. For a smooth loft, the new cross-sections lie on its curve, and the new wing has straight
        pieces between them (`loft="straight"`). Of a straight wing whose twist changes along a section between two
        different airfoils, the new cross-sections lie off its ruled surface, by about 1e-3 of the chord where the twist
        changes by 20 degrees (from naca0012 to e423): the ruling of each x/c joins the two airfoils' points as each
        cross-section turns them, so the section between is the sum of the two airfoils turned by different angles,
        which no `WingXSec` (one airfoil, at one chord and one twist) holds. (Of one airfoil, the turned sums are that
        airfoil, turned: there they lie on it.) Beside a kink, the skin of the new cross-sections (for `volume()`,
        `signed_distance()`, meshes and CAD) lies in the planes that cut the whole's skin there, which turn from one
        end's plane (bisecting the kink) to the other's; between two different airfoils, the whole's cut is in no plane,
        and the pieces lie off it by up to about 1e-3 of the chord (1e-4 to 9e-4 of the volume) at kinks of 10 to 30
        degrees, more at larger ones: where a section's pieces are more than 1e-3 of its volume off, a warning says so,
        with the cures. Each new cross-section carries its plane, in the terms of its own frame: it moves with an edit
        of the cross-section, and stays with it in a copy or another wing. The analyses see the new cross-sections as
        given. Control surfaces stay on their sections: each piece has those of
        the section that it is a part of. A placed smooth wing (in `airplane.wings`) is the 4 pieces of each section
        of the curve; it splits each section of the curve into `ratio` pieces, but at least 4, so that an analysis's
        `spanwise_resolution` counts per section as given. Very fine pieces of a wing that bends can fold where its curve does not (the root of
        a smooth V-tail from 64 pieces on), as a straight wing's short sections beside a kink do: `volume()` of them
        then raises.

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
        return self._subdivided(ratio, spacing_function)

    def _subdivided(
        self, ratio: int, spacing_function: Callable[[float, float, int], np.ndarray] = np.linspace, *, planes: bool = True
    ) -> "Wing":
        """
        `subdivide_sections()`; with `planes=False`, for what reads no skin (the analyses, by the cross-sections as given),
        its pieces carry no planes of the whole's skin (`_carry_planes()`), which cost a fifth of the time, nor warn of
        them: their `volume()`, distance, meshes and drawings are then those of their own frames.
        """
        if not (ratio >= 2 and isinstance(ratio, int)):
            raise ValueError("`ratio` must be an integer greater than or equal to 2.")
        if self._curve is not None:  # The pieces of a placed smooth wing: as many per interval of its curve
            from aerosandbox.geometry._loft import PIECES

            return self._curve._subdivided(max(ratio, PIECES), spacing_function, planes=planes)
        if len(self.xsecs) == 0:
            raise ValueError(f"Wing '{self.name}' has no cross-sections.")

        chords = stack_attribute(self.xsecs, "chord")
        twists = stack_attribute(self.xsecs, "twist_deg")
        new_xsecs = []
        span_fractions_along_section = spacing_function(0, 1, ratio + 1)[:-1]
        mixed: list[bool] = []  # Of each section, whether its airfoils differ
        # The vector from the leading to the trailing edge of each cross-section, in x and z
        chord_vectors = [
            [chords[j] * function(twists[j]) for j in range(len(self.xsecs))]
            for function in (np.cosd, np.sind)
        ]
        curve = self._curve_of_loft()
        if curve is not None:
            from aerosandbox.geometry._loft import weights

            xyz_les = [xsec.xyz_le for xsec in self.xsecs]
            shapes = self._curve_shape_table()[0]

        for i, (xsec_a, xsec_b) in enumerate(zip(self.xsecs[:-1], self.xsecs[1:])):
            has_span = self._section_has_span(i)
            has_one_airfoil = xsec_a.airfoil is xsec_b.airfoil
            if not has_one_airfoil:  # (Airfoils of other numbers differ, at once: comparing them takes long)
                keys = [_airfoil_key(x.airfoil) for x in (xsec_a, xsec_b)]
                has_one_airfoil = (None in keys or keys[0] == keys[1]) and _are_known_to_be_equal(xsec_a.airfoil, xsec_b.airfoil)
            same_points = None if has_one_airfoil else _have_the_same_points([xsec_a.airfoil, xsec_b.airfoil])
            mixed.append(not has_one_airfoil)

            for s in span_fractions_along_section:
                if s == 0:
                    new_xsecs.append(xsec_a)
                    continue

                a_weight = 1 - s
                b_weight = s

                if curve is not None and curve[1][i]:
                    w = weights(*curve, i, s)
                    xyz_le = blend(w, xyz_les)
                    chord_x, chord_z = (blend(w, values) for values in chord_vectors)
                    airfoil = _get_airfoil_of_curve(self.xsecs, shapes[i], s, curve, self.name)
                else:
                    # The surface between two cross-sections is ruled, so the vector from the leading to
                    # the trailing edge varies linearly. (The twist angle does not, if the wing tapers.)
                    chord_x, chord_z = [
                        values[i] * a_weight + values[i + 1] * b_weight
                        for values in chord_vectors
                    ]

                    xyz_le = xsec_a.xyz_le * a_weight + xsec_b.xyz_le * b_weight
                    if not has_span:  # Keep the same expressions, so that it still has none
                        xyz_le = np.array(
                            [xyz_le[0], xsec_a.xyz_le[1], xsec_a.xyz_le[2]]
                        )
                    airfoil = (
                        xsec_a.airfoil
                        if has_one_airfoil
                        else _get_airfoil_of_loft(xsec_a, xsec_b, s, same_points)
                    )

                new_xsecs.append(
                    WingXSec(
                        xyz_le=xyz_le,
                        chord=(chord_x**2 + chord_z**2) ** 0.5,
                        twist_deg=np.arctan2d(chord_z, chord_x),
                        airfoil=airfoil,
                        # Copies, so that each can be deflected on its own
                        control_surfaces=[
                            surf.copy() for surf in xsec_a.control_surfaces
                        ],
                        analysis_specific_options=xsec_a.analysis_specific_options,
                    )
                )

        new_xsecs.append(self.xsecs[-1])

        new_wing = Wing(
            name=self.name,
            xsecs=new_xsecs,  # A straight loft
            symmetric=self.symmetric,
            color=self.color,
            analysis_specific_options=self.analysis_specific_options,
        )
        if self._x_axis is not None:
            new_wing._x_axis = self._x_axis
        new_wing._span_sign_given = self._span_sign_given
        if planes:
            self._carry_planes(new_wing, span_fractions_along_section, curve)
            self._warn_of_cut_planes(new_wing, mixed, len(span_fractions_along_section))
        return new_wing.copy()  # So that it shares nothing with this one

    def _carry_planes(self, pieces: "Wing", fractions, curve: tuple | None) -> None:
        """
        Give the cut cross-sections of `pieces` (of `subdivide_sections()`, at these fractions of each section; `curve`:
        its `_curve_of_loft()`) the planes of the whole's skin there, where their own frames are not those
        (`WingXSec._skin_plane`, in the terms of their own frames, so that they move with an edit). Of a straight section
        with a kink at an end (where the directions of the sections with a span before and after a cross-section differ;
        where they are unknowns of an `Opti`, or traced, at every cross-section), an end that carries a plane, or an end
        that the plane of symmetry cuts (`_skin_frames()`): the blend of its ends' skins, as the whole's ruled surface
        is cut there. Of a curved section at a cut root: its own frame, moved by the root's cut times
        max(0, 1 - PIECES t) (t from the root), as the curve's first piece is. Else none: a cut cross-section's own frame
        is normal to its section, and was 1e-3 of the volume apart beside a kink, however many pieces.
        """
        from aerosandbox.geometry._loft import PIECES

        xyz_le = stack_attribute(self.xsecs, "xyz_le")
        if type(xyz_le) is onp.ndarray and self._x_axis is None:  # Of numbers, as `_frames_of_numbers()`, at once
            vectors = (xyz_le[1:] - xyz_le[:-1]) * _YZ
            has_span = ~(onp.add.reduce(vectors**2, axis=1) <= 1e-16)
            values = vectors / onp.where(has_span, onp.linalg.norm(vectors, axis=1), 1)[:, None]
        else:
            has_span = onp.array([self._section_has_span(i) for i in range(len(self.xsecs) - 1)], dtype=bool)
            if not has_span.any():  # (No frames: `_get_span_directions()` raises)
                return None
            directions = self._get_span_directions()[0]
            values = onp.asarray(np.get_value(directions), dtype=float) if np.is_number(directions) else None
        sections = onp.flatnonzero(has_span)
        if not len(sections):
            return None

        def is_kink(e: int) -> bool:
            before, after = sections[sections < e], sections[sections >= e]
            if not len(before) or not len(after):  # An end of the wing
                return False
            return values is None or bool(onp.any(values[before[-1]] != values[after[0]]))

        root_section, root = None, None
        if self.symmetric and self._seam is None:
            root_cut = self._root_cut()
            if root_cut is not None and (np.library_of(root_cut[2]) is not None or root_cut[2]):
                root = root_cut[1]
                root_section = int(sections[0] if root == 0 else sections[-1])
        ts = onp.asarray(np.get_value(fractions), dtype=float)
        n = len(ts)
        rows = []  # (row, start, end, fraction of the end, fraction of the root's cut: -1 to blend the ends)
        last = len(pieces.xsecs) - 1
        for i in sections:
            curved = curve is not None and curve[1][i]
            carried = any(self.xsecs[e]._skin_plane is not None for e in (i, i + 1))
            for k, t in enumerate(ts):
                if t == 0:
                    continue
                if not curved and (is_kink(i) or is_kink(i + 1) or carried or i == root_section):
                    rows.append((i * n + k, i * n, (i + 1) * n, t, -1.0))
                elif curved and i == root_section and (f := 1 - PIECES * (t if root == 0 else 1 - t)) > 0:
                    rows.append((i * n + k, 0 if root == 0 else last, 0 if root == 0 else last, t, f))
        if not rows:
            return None
        rows_of = onp.array(rows)
        j, a, b = (rows_of[:, m].astype(int) for m in range(3))
        _, own, skin, _ = pieces._skin_geometry()  # Of its ends, as they are
        positions, chords = (stack_attribute(pieces.xsecs, name) for name in ("xyz_le", "chord"))
        xp = onp if all(type(v) is onp.ndarray for v in (*own, *skin, positions, chords)) else np  # (Numbers at once)
        blends = onp.reshape(rows_of[:, 4] < 0, (-1,) + (1,) * (len(np.shape(own[0])) - 1))
        t, fade = (onp.reshape(rows_of[:, m], blends.shape) for m in (3, 4))
        below = xp.where(chords[j] == 0, 1, chords[j])
        weights = [((1 - t[..., 0]) * chords[a] / below)[..., None], (t[..., 0] * chords[b] / below)[..., None]]
        scale = fade * (chords[a] / below)[..., None]  # Of the root's cut (`a`: the root)
        target = [
            xp.where(blends, (1 - t) * skin[0][a] + t * skin[0][b], positions[j] - fade * (positions[a] - skin[0][a])),
            *(
                xp.where(
                    blends,
                    weights[0] * skin[m + 1][a] + weights[1] * skin[m + 1][b],
                    own[m][j] - scale * (own[m][a] - skin[m + 1][a]),
                )
                for m in (0, 2)
            ),
        ]
        target[0] = target[0] - positions[j]
        axes = [axis[j] for axis in own]
        planes = xp.stack([
            xp.stack([xp.sum(v * axis, axis=-1) / xp.sum(axis * axis, axis=-1) for axis in axes], axis=1) for v in target
        ], axis=1)  # (row, row of the plane, axis, ...)
        for r, row in enumerate(j):
            pieces.xsecs[int(row)]._skin_plane = planes[r]
        return None

    def _warn_of_cut_planes(self, pieces: "Wing", mixed: list[bool], n: int) -> None:
        """
        Warn of each section between two different airfoils whose pieces (`pieces`, `n` of each section, of
        `subdivide_sections()`) have cut planes of the whole's skin that turn (`_carry_planes()`) and a volume off the
        whole's section by more than 1e-3: there the whole's cross-sections lie in no plane, and the pieces' can't follow
        them (see `_with_carried_planes()`). Exactly, by `volume(per_section=True)` of both, where the wing is numbers
        (0.3 to 0.6 ms), only where an estimate says that it may be near; not where it folds (its `volume()` says so).
        """
        sections = [
            i for i, m in enumerate(mixed)
            if m and any(x._skin_plane is not None for x in pieces.xsecs[i * n + 1 : (i + 1) * n])
        ]
        if not sections or _CHECKING_PIECES.get() or not all(
            np.is_number([x.xyz_le, x.chord, x.twist_deg]) and _numbers_key(x.airfoil) is not None for x in self.xsecs
        ):  # (Not of the pieces that `volume()` of a smooth wing makes while this checks it)
            return None
        ### First an estimate, about B / 30 of the volume (the reviewer's, 2027-01-02), B = max|z_a - z_b| |V_a - V_b| / (4 t),
        ### of the airfoils' z/c at the same x/c, their ends' zg and the thinner one's thickness: about the miss on his random
        ### wings, and up to 12 times more beside gentle kinks; so the volumes only where it is above a tenth of 1e-3
        from aerosandbox.geometry._chart import chart_of

        skin, angles, near = pieces._skin_geometry()[2], onp.linspace(0, onp.pi, 33), []
        for i in sections:
            try:
                z = onp.asarray(
                    [[chart_of(x.airfoil).evaluate(side, angles)[1] for side in (0, 1)] for x in self.xsecs[i : i + 2]],
                    dtype=float,
                )  # (end, side, angle)
            except ValueError:  # (An airfoil without coordinates: its error comes where they are read)
                continue
            thickness = max(float(onp.min(onp.max(z[:, 0] - z[:, 1], axis=-1))), 1e-12)
            turn = onp.linalg.norm(onp.asarray(skin[3][(i + 1) * n] - skin[3][i * n], dtype=float))
            if onp.max(onp.abs(z[0] - z[1])) * turn / 4 / thickness / 30 > 1e-4:
                near.append(i)
        if not near:
            return None
        sections = near
        import warnings

        checking = _CHECKING_PIECES.set(True)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                whole = onp.asarray(self.volume(per_section=True), dtype=float)
                parts = onp.asarray(pieces.volume(per_section=True), dtype=float)
        except ValueError:  # It folds
            return None
        finally:
            _CHECKING_PIECES.reset(checking)
        for i in sections:
            miss = onp.sum(parts[i * n : (i + 1) * n]) / whole[i] - 1 if whole[i] != 0 else 0.0
            if abs(miss) > 1e-3:
                warnings.warn(
                    f"The pieces of section {i} of the wing '{self.name}' (between cross-sections {i} and {i + 1}) from "
                    f"`subdivide_sections()` have {miss:+.2g} of its volume: beside a kink, the whole's skin between two "
                    "different airfoils lies in no plane, and the pieces' cross-sections (each an airfoil in a plane) "
                    "can't follow it, so their volume, mass, distance, meshes and drawings are off by as much. For "
                    "those, use the wing itself; or give both ends of the section the same airfoil, or add a "
                    "cross-section of the kink's airfoil beside it, so that the airfoil changes where the wing is "
                    "straight.",
                    stacklevel=_user_stacklevel(),
                )
        return None

    def _curve_shape_table(self) -> tuple[dict, list | None, tuple | None]:
        """
        For a smooth loft: `_curve_shapes()` of each section that curves, {section: shapes}; the charts of the
        cross-sections' airfoils (`_charts()`, None if they all have one); and the key under which a wing of numbers
        keeps them (None if not), which the samples of `_curve_samples()` are kept under, too.
        """
        loft_curve = self._curve_of_loft()
        assert loft_curve is not None
        h2, bends = loft_curve
        charts = None if all(x.airfoil is self.xsecs[0].airfoil for x in self.xsecs) else self._charts()
        key = None
        inputs = [stack_attribute(self.xsecs, name) for name in ("xyz_le", "chord")]
        if charts is not None and all(type(a) is onp.ndarray and a.dtype == onp.float64 for a in inputs):
            keys = [c.key() for c in charts]
            if None not in keys:
                key = ("curve shapes", tuple(keys), tuple(bends), *(a.tobytes() for a in inputs))
        kept = None if key is None else _kept(key)
        if kept is None:
            kept = {int(i): _curve_shapes(self.xsecs, h2, bends, int(i), charts) for i in onp.flatnonzero(bends)}
            if key is not None:
                _keep(key, kept)
        return kept, charts, key

    def _curve_samples(self, shapes: dict, charts: list, key: tuple | None) -> tuple[list, dict, Any]:
        """
        `_outline_samples()` of the cross-sections' airfoils and of the tangents of `_curve_shape_table()`, at the same
        nodes: (of each cross-section, {id of the tangent: its samples}, the weights), kept under its `key`.
        """
        from aerosandbox.geometry._chart import samples

        tangents = [s for items, _, _ in shapes.values() for s in items if isinstance(s, _Tangent)]
        kept = None if key is None else _kept(("samples",) + key)
        if kept is None:
            unique = list({id(c): c for c in charts}.values())
            parts, w = samples(unique + [s.chart for s in tangents])
            parts = [onp.array(onp.stack(p), dtype=float) if np.is_number(p) else np.stack(p) for p in parts]
            of_chart = {id(c): p for c, p in zip(unique, parts)}
            kept = ([of_chart[id(c)] for c in charts], [p for p in parts[len(unique) :]], w)
            if key is not None:
                _keep(("samples",) + key, kept)
        return kept[0], {id(s): p for s, p in zip(tangents, kept[1])}, kept[2]

    def _curve_of_loft(self) -> tuple | None:
        """
        For a smooth loft, the squared knot length of each section (interval) and which sections curve, the arguments
        of `aerosandbox.geometry._loft.weights()`; None for a straight one.
        """
        if self.loft != "smooth":
            return None
        from aerosandbox.geometry._loft import curved_intervals

        curved = curved_intervals([xsec.crease for xsec in self.xsecs])
        h2 = [np.sum((b.xyz_le - a.xyz_le) ** 2) for a, b in zip(self.xsecs[:-1], self.xsecs[1:])]
        return h2, curved

    def _integrate_on_curve(
        self, sectional, integrand: Callable[[dict], Any], span_type: str = "yz"
    ):
        """
        A value for each section, as `sectional`, but for the sections of a smooth loft that curve, the integral of
        `integrand` (a function of the weights of the cross-sections at a point of the curve) along its span, as in
        `span(type=span_type)`: along the curve through the quarter-chord points. By Gauss quadrature
        (`_loft.GAUSS_NODES`), converged to rounding.
        """
        curve = self._curve_of_loft()
        if curve is None or not any(curve[1]):
            return sectional
        from aerosandbox.geometry._loft import GAUSS_NODES, GAUSS_WEIGHTS, weights

        quarter_chords = self._compute_points(0.25)
        values = []
        for i, curved in enumerate(curve[1]):
            if not curved:
                values.append(sectional[i])
                continue
            slopes = blend(
                weights(*curve, i, GAUSS_NODES, derivative=True), quarter_chords
            )  # (node, xyz)
            if span_type == "yz" and self._x_axis is not None:
                slopes = self._project_on_span_plane(slopes)
            else:
                slopes = np.stack(
                    [slopes[:, "xyz".index(axis)] for axis in span_type], axis=-1
                )
            lengths = GAUSS_WEIGHTS * square_root(np.sum(slopes**2, axis=-1))
            at_nodes = integrand(weights(*curve, i, GAUSS_NODES))
            if np.ndim(at_nodes) > 1:
                lengths = lengths[:, None]
            values.append(np.sum(lengths * at_nodes, axis=0))
        return np.stack(values)

    def _frames_of_curve(self, span_directions: tuple | None = None) -> tuple[list[bool], tuple]:
        """
        For a smooth loft, which sections curve (and have a span), and the frames (xg, yg, zg) of the cross-sections
        that follow its curve: their span directions are the tangents of the curve of the leading edges on both sides.
        """
        from aerosandbox.geometry._loft import weights

        loft_curve = self._curve_of_loft()
        assert loft_curve is not None
        directions = self._get_span_directions() if span_directions is None else span_directions
        curved = [bool(c and h) for c, h in zip(loft_curve[1], directions[1])]
        if not any(curved):
            return curved, self._compute_frames(span_directions=directions)
        xyz_le = stack_attribute(self.xsecs, "xyz_le")
        tangents = [
            self._get_span_directions(
                np.stack([blend(weights(*loft_curve, i, u, derivative=1), xyz_le) for i in range(len(curved))])
            )[0]
            for u in (1.0, 0.0)
        ]
        return curved, self._compute_frames(tangents)

    def _moments_of_curve(self, n_nodes: int = 0) -> dict[int, list]:
        """
        For each section of a smooth loft that curves, the integrals of 1, x, y, z, x^2, y^2, z^2, xy, yz, xz over the
        volume that its curved surface encloses, with (x, y, z) relative to the leading edge of the first cross-section, as
        {section: [the 10]}. The surface is that of `signed_distance()` (see `_signed_distance._Curve`), the limit of
        the straight pieces of `subdivide_sections()`, with the curves of the airfoils (at the same x/c, see `_chart`) in each
        cross-section, blended as `_get_airfoil_of_curve()` blends the airfoils, and cut at the root as
        `_skin_frames()` cuts it. The cross-section at the fraction t of a section is P = O + x U + z V, with (x, z)
        its outline; by Reynolds' transport theorem, the integral of f over the volume grows along t by the integral
        of f(P) (dP/dt . N) over the cross-section, N = U x V, which needs its moments up to the third order
        (`_loft.outline_moments()`). Integrated in t by Gauss-Legendre quadrature with `n_nodes` points per section
        (by default those of `_loft.GAUSS_NODES`; the first piece of a cut root on its own), converged to rounding.
        """
        from aerosandbox.geometry._loft import (
            GAUSS_NODES, GAUSS_WEIGHTS, PIECES, POWERS, cross, dot, outline_moments, section_integrals, unit, weights
        )

        loft_curve = self._curve_of_loft()
        assert loft_curve is not None
        h2, bends = loft_curve
        directions = self._get_span_directions()
        curved, (xg, yg, zg) = self._frames_of_curve(directions)
        if not any(curved):
            return {}
        xyz_le = stack_attribute(self.xsecs, "xyz_le")
        chords = stack_attribute(self.xsecs, "chord")
        x_axis = onp.array([1.0, 0, 0]) if self._x_axis is None else self._x_axis
        sign = self._span_sign()
        cosines = np.sum(xg * x_axis, axis=1)  # The chord vectors in the frames' terms, as in `signed_distance()`
        sines = -np.sum(xg * np.cross(0 * yg + x_axis, yg), axis=1)
        skin = self._skin_frames((xg, yg, zg), span_directions=directions)
        origin = xyz_le[0]
        columns = [[xyz_le[:, k] - origin[k] for k in range(3)], [chords * cosines], [chords * sines]]
        cuts = None
        ### The section at the root, and its cross-section there: the last, for a wing given from the tip (as
        ### `_root_cut()` decides), whose last piece is cut
        root_cut = self._root_cut(directions)
        root_last = root_cut is not None and self._seam is None and root_cut[1] == len(self.xsecs) - 1
        first = int(np.flatnonzero(directions[1])[-1 if root_last else 0])
        end = first + 1 if root_last else first
        if curved[first] and root_cut is not None:  # As `_curve_frames()` cuts the first piece
            cuts = [xyz_le[end] - skin[0][end], (xg[end] - skin[1][end]) * chords[end],
                    (zg[end] - skin[3][end]) * chords[end]]
        cut_piece = (1 - 1 / PIECES, 1.0) if root_last else (0.0, 1 / PIECES)  # In t

        coordinates, sample_weights = self._outline_samples()  # Of the airfoils' curves
        shapes, charts, shapes_key = self._curve_shape_table()
        tangent_samples: dict[int, Any] = {}
        if any(isinstance(s, _Tangent) for items, _, _ in shapes.values() for s in items):  # All at the same nodes
            assert charts is not None
            coordinates, tangent_samples, sample_weights = self._curve_samples(shapes, charts, shapes_key)
        numbers = np.is_number(coordinates) and np.is_number(list(tangent_samples.values()))
        nodes, node_weights = GAUSS_NODES, GAUSS_WEIGHTS
        if n_nodes:  # (To check the convergence)
            nodes, node_weights = onp.polynomial.legendre.leggauss(n_nodes)
            nodes, node_weights = (nodes + 1) / 2, node_weights / 2

        def integrals(i: int, start: float, stop: float) -> list:
            t = start + (stop - start) * nodes
            w = [weights(h2, bends, i, t, derivative=d) for d in range(3)]

            def mix(d, values):
                return blend(w[d], values)

            o = [[mix(d, c) for c in columns[0]] for d in range(3)]
            cx, cz = ([mix(d, c[0]) for d in range(2)] for c in columns[1:])
            ### The span direction: the tangent of the leading edges, normal to x; its derivative, of a unit vector
            s = [[a[k] - dot(a, x_axis) * x_axis[k] for k in range(3)] for a in o[1:]]
            span, span1 = ([sign * a for a in x] for x in unit(*s))
            n, n1 = cross(x_axis, span), cross(x_axis, span1)
            u = [cx[0] * x - cz[0] * m for x, m in zip(x_axis, n)]
            u1 = [cx[1] * x - cz[1] * m - cz[0] * m1 for x, m, m1 in zip(x_axis, n, n1)]
            v = [cx[0] * m + cz[0] * x for x, m in zip(x_axis, n)]
            v1 = [cx[1] * m + cx[0] * m1 + cz[1] * x for x, m, m1 in zip(x_axis, n, n1)]
            p, p1 = o[0], o[1]
            if cuts is not None and i == first and (start, stop) == cut_piece:  # Moved by a fraction of the cut
                fraction = 1 - PIECES * ((1 - t) if root_last else t)  # 1 at the root, 0 at the piece's other end
                slope = PIECES if root_last else -PIECES
                p, u, v = ([a - fraction * c for a, c in zip(axis, cut)] for axis, cut in zip((p, u, v), cuts))
                p1, u1, v1 = ([a - slope * c for a, c in zip(axis, cut)] for axis, cut in zip((p1, u1, v1), cuts))

            ### The moments of the cross-section, of the outlines of its 4 shapes (`_curve_shapes()`: the airfoils and
            ### their tangents) times their shares, as `_get_airfoil_of_curve()` has them
            items, omegas, sigmas = shapes[i]
            f = _curve_shares(omegas, sigmas, t)
            outlines_k = [coordinates[s] if isinstance(s, (int, onp.integer)) else tangent_samples[id(s)] for s in items]
            groups: dict[int, list] = {}  # Of the shapes with the same outline
            for k, outline in enumerate(outlines_k):
                groups.setdefault(id(outline), []).append(k)
            if len(groups) == 1:
                outline = outlines_k[0]
                m = (
                    [0 * t + f for f in _blended_moments([outline], sample_weights)[0]] if numbers
                    else outline_moments(outline, sample_weights)
                )
            else:
                shares = [sum(f[k] for k in group) for group in groups.values()]
                outlines = [outlines_k[group[0]] for group in groups.values()]
                ### At each node: the outline there, (node, 4, sample), and its moments (`_loft.outline_moments()`)
                x, z, dz = (
                    sum(np.reshape(s, (-1, 1)) * o[None, c] for s, o in zip(shares, outlines)) for c in (0, 1, 3)
                )
                if np.is_number(x) and np.is_number(z) and np.is_number(dz):  # All products of powers at once
                    xs, zs = [x * sample_weights * dz], [onp.ones_like(z)]
                    for _ in range(3):
                        xs.append(xs[-1] * x)
                        zs.append(zs[-1] * z)
                    products = onp.einsum("ptn,qtn->tpq", onp.stack(xs), onp.stack(zs))
                    m = [products[:, p, q] / (p + 1) for p, q in POWERS]
                else:
                    m = [np.sum(sample_weights * x ** (p + 1) * z**q * dz, axis=-1) / (p + 1) for p, q in POWERS]

            return section_integrals((p, p1), (u, u1), (v, v1), m, (stop - start) * node_weights)

        moments = {}
        for i in onp.flatnonzero(curved):
            if cuts is not None and i == first:
                cut = [(0.0, 1 - 1 / PIECES), cut_piece] if root_last else [cut_piece, (1 / PIECES, 1.0)]
                parts = [integrals(i, *span) for span in cut]
                values = [a + b for a, b in zip(*parts)]
            else:
                values = integrals(i, 0.0, 1.0)
            orientation = np.where(values[0] < 0, -1, 1)  # Positive, however the outlines and sections run
            moments[int(i)] = [orientation * value for value in values]
        return moments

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
            airfoil, turns = xsec.airfoil, []
            for hinge_point in sorted(deflections, reverse=True):  # From back to front
                degrees = deflections[hinge_point]
                camber, thickness = airfoil.local_camber(hinge_point), airfoil.local_thickness(hinge_point)
                turns.append((hinge_point, np.where(degrees > 0, camber - thickness / 2, camber + thickness / 2), degrees))
                airfoil = airfoil.add_control_surface(
                    deflection_deg=degrees, hinge_point_x=hinge_point
                )
            # Rescale, so that the trailing edge is at x/c = 1 again
            x_TE = (airfoil.x()[0] + airfoil.x()[-1]) / 2
            new_xsec = xsec.copy()
            new_xsec.airfoil = _DeflectedAirfoil(
                airfoil.scale(1 / x_TE, 1 / x_TE).coordinates, xsec.airfoil, turns, 1 / x_TE
            )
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

        right.symmetric = False
        return [right, make_wing(-1)._mirrored()]

    def _mirrored(self) -> "Wing":
        """Return the left half of a symmetric wing, from tip to root, as a wing of its own."""
        left = self.copy()
        left.xsecs = [xsec.copy() for xsec in reversed(left.xsecs)]
        for xsec in left.xsecs:
            xsec.xyz_le = xsec.xyz_le * np.array([1, -1, 1])
            if xsec._skin_plane is not None:  # In the terms of the mirrored frame, whose yg is the mirror image's, reversed
                xsec._skin_plane = xsec._skin_plane * onp.reshape(_MIRROR, (1, 3) + (1,) * (len(np.shape(xsec._skin_plane)) - 2))
        left.symmetric = False
        return left

    def _get_bodies(self) -> list["Wing"]:
        """
        Return the closed bodies of this wing, with its deflected control surfaces, as wings with `symmetric=False`.

        A symmetric wing is one body from tip to tip, or two if its root is farther from the XZ plane than 0.1% of its
        largest chord. A root closer than that, such as from rounding in a file, is moved onto the plane.
        """
        if np.get_value(self._root_is_last()) == 1:  # From the root, the same wing
            return self._reversed()._get_bodies()
        right, *left = self._with_deflected_shape()
        if not self.symmetric:
            return [right]
        left = left[0] if left else right._mirrored()
        right = copy.copy(right)
        right.symmetric = False
        y = np.abs(np.get_value(stack_attribute(right.xsecs, "xyz_le")[:, 1]))
        tolerance = _plane_of_symmetry_tolerance(np.get_value(stack_attribute(right.xsecs, "chord")))  # (NaN: cut)
        if np.all(y < tolerance):  # A fin on the XZ plane, whose halves are the same
            return [right]
        if y[0] >= tolerance:
            return [right, left]
        root = right.xsecs[0].copy()
        root.xyz_le = root.xyz_le * np.array([1, 0, 1])
        right.xsecs = left.xsecs[:-1] + [root] + right.xsecs[1:]
        right._seam = len(left.xsecs) - 1  # Its skin is cut there, as that of the symmetric wing (`_skin_frames()`)
        return [right]

    @on_pieces
    def _closed_skin(self, size: float) -> tuple[np.ndarray, Callable, np.ndarray]:
        """
        Return triangles that cover this wing, a function that computes their points, and for each triangle 0, as a
        wing has no open ends; see `ClosedSurface`.

        Parameters
        ----------
        size : float
            About how far apart the points are along the chord, in its middle [m]. They are closer at both ends.
        """
        self._check_folds("its closed surface would be wrong")
        skins = [body._closed_skin_of_body(size) for body in self._get_bodies()]
        starts = np.cumsum([0] + [np.max(faces) + 1 for faces, _ in skins])

        def get_points(wing: "Wing") -> np.ndarray:
            bodies = wing._get_bodies()
            return np.concatenate([f(body) for (_, f), body in zip(skins, bodies)])

        faces = np.concatenate([f + i for (f, _), i in zip(skins, starts)])
        return faces, get_points, np.zeros(len(faces), dtype=int)

    def _closed_skin_of_body(self, size: float) -> tuple[np.ndarray, Callable]:
        """Do what `_closed_skin()` does, for one body."""
        chords = np.get_value(stack_attribute(self.xsecs, "chord"))
        n_per_side = int(np.maximum(1.6 * np.max(chords) / size, 8)) + 1
        n_rows = 2 * n_per_side - 1
        tip = len(self.xsecs) - 1

        from aerosandbox.geometry._chart import chart_of, outline, spaced_angles

        # At the same x/c of each airfoil, sine-spaced: as dense at the nose as evenly in the angle of their charts, and
        # about even at the trailing edge (the line of a nose of two points, a thousandth of the chord, is left out, so
        # that both sides have the same rows)
        self._charts()  # (Its check of the joins)
        upper = lower = spaced_angles(n_per_side, np.sinspace)
        angles_key = (upper.tobytes(),)

        def repanel(airfoil: Airfoil) -> np.ndarray:  # Kept while they are numbers (see `_cached()`)
            key = _airfoil_key(airfoil)
            return _cached(
                None if key is None else ("spaced", key, angles_key),
                lambda: outline(chart_of(airfoil), upper, lower),
            )

        def get_corners(wing: "Wing") -> np.ndarray:  # (row along the span, xsec, xyz)
            coordinates = [repanel(x.airfoil) for x in wing.xsecs]
            return wing._skin_points(
                np.stack([c[:, 0] for c in coordinates], axis=1),
                np.stack([c[:, 1] for c in coordinates], axis=1),
            )

        ### Rows along the span, from the trailing edge over the upper side. Their points are as far apart as the rows,
        # times _STRETCH, and the same on both sides of the trailing edge.
        corners = np.get_value(get_corners(self))
        gaps = np.linalg.norm(np.diff(corners, axis=0), axis=2)
        gaps = np.maximum(np.append(gaps, gaps[-1:], 0), np.append(gaps[:1], gaps, 0))
        widths = mesh_utils._STRETCH * np.maximum(np.maximum(gaps, gaps[::-1]), size / 8)
        lengths = np.linalg.norm(np.diff(corners, axis=1), axis=2)
        lengths = np.maximum(lengths, lengths[::-1])
        a, b = widths[:, :-1], widths[:, 1:]  # The steps grow geometrically from a to b
        ratios = np.where(np.isclose(a, b), 1.0, b / a)
        logs = np.log(np.where(ratios == 1, 2, ratios))
        mean_steps = np.where(ratios == 1, a, (b - a) / logs)
        n = np.maximum(np.ceil(lengths / mean_steps - 1e-6), 1).astype(int)
        positions = []
        for ns, rs in zip(n, ratios):
            f = [np.arange(m) / m for m in ns]
            f = [g if r == 1 else (r**g - 1) / (r - 1) for g, r in zip(f, rs)]
            positions.append(np.concatenate([i + g for i, g in enumerate(f)] + [[tip]]))
        starts = np.cumsum([0] + [len(p) for p in positions])
        rows = np.split(np.arange(starts[-1]), starts[1:-1])
        # The lower side mirrors the triangles of the upper side, so that they don't cross where the airfoil is thin
        faces = []
        for i in range(n_rows):
            a, b = (i - 1, i) if i < n_per_side else (i, i - 1)
            strip = mesh_utils._zip_rows(rows[a], rows[b], positions[a], positions[b])
            faces.append(strip if i < n_per_side else strip[:, ::-1])
        # Where each point is: its row, its position along the span, and how far it is on the way to the opposite row
        row = [np.repeat(np.arange(n_rows), np.diff(starts))]
        position, inside = [*positions], [np.zeros(starts[-1])]

        ### The flat ends, with columns of points from the upper to the lower side
        total = starts[-1]
        for end, direction in ((0, -1), (tip, 1)):
            columns, heights = [], []
            for i in range(n_per_side):
                a, b = i, n_rows - 1 - i
                height = np.linalg.norm(corners[a, end] - corners[b, end])
                # None on the trailing edge, which is one triangle wide
                m = int(height / widths[i, end]) if i > 0 else 0
                first, last = rows[a][[-bool(end)]], rows[b][[-bool(end)]]
                columns.append(np.concatenate([first, total + np.arange(m), last]))
                heights.append(np.linspace(0, 1, m + 2))
                row.append(np.full(m, i))
                position.append(np.full(m, end))
                inside.append(heights[-1][1:-1])
                total += m
            c, h = columns, heights
            for i in range(1, n_per_side):
                strip = mesh_utils._zip_rows(c[i - 1], c[i], h[i - 1], h[i])
                faces.append(strip[:, ::direction])

        row, position, inside = map(np.concatenate, (row, position, inside))
        section = np.minimum(position.astype(int), tip - 1)
        fraction, inside = (position - section)[:, None], inside[:, None]

        def get_points(wing: "Wing") -> np.ndarray:
            corners = get_corners(wing)

            def on_row(i):
                a, b = corners[i, section], corners[i, section + 1]
                return (1 - fraction) * a + fraction * b

            return (1 - inside) * on_row(row) + inside * on_row(n_rows - 1 - row)

        faces = np.concatenate(faces)
        return faces[:, ::-1] if self._is_turned_over() else faces, get_points

    def _compute_points(
        self,
        x_nondim,
        z_nondim=0,
        frames: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """
        Compute points in the planes of the cross-sections.

        Parameters
        ----------
        x_nondim, z_nondim
            Where the points are, as fractions of the chord: from the leading edge along the chord line, and normal to
            it. Each is a number, or an array whose last axis is the cross-sections, such as (n_points, n_xsecs).
        frames
            The result of `_compute_frames()`, if it is already known.

        Returns
        -------
        np.ndarray
            The points in geometry axes [m]. The last two axes are the cross-sections and [x, y, z].
        """
        xg, _, zg = self._compute_frames() if frames is None else frames
        chords = stack_attribute(self.xsecs, "chord")
        return stack_attribute(self.xsecs, "xyz_le") + (
            (x_nondim * chords)[..., None] * xg + (z_nondim * chords)[..., None] * zg
        )

    def _root_cut(self, span_directions: tuple | None = None) -> tuple[np.ndarray, int, Any, np.ndarray] | None:
        # `_frames_of_numbers()` repeats this for a wing of plain numbers: a change here goes there too
        """
        Where the skin of a symmetric wing is cut at its root (see `_skin_frames()`): which cross-sections are cut (an
        array of bools), the root's index, whether they are (a bool, or an array where JAX traces the geometry), and
        the direction of the section next to them, along which they move (as the frames' y-axes); or None if not.
        `span_directions`: what `_get_span_directions()` gives, if the caller has it.
        """
        n = len(self.xsecs)
        if n < 2 or not (self.symmetric or self._seam is not None):
            return None
        directions, has_span = self._get_span_directions() if span_directions is None else span_directions
        sections = np.flatnonzero(has_span)
        index = np.arange(n)
        if self._seam is not None:  # A body from tip to tip, whose right half starts at the seam
            root, section = self._seam, sections[sections >= self._seam][0]
            at_root = (index >= root) & (index <= section)
        elif np.get_value(self._root_is_last()) == 1:
            root, section = n - 1, sections[-1]
            at_root = index > section
        else:
            root, section = 0, sections[0]
            at_root = index <= section

        def decide(xyz_le, chords, span_y):
            on_plane = _lies_on_plane_of_symmetry(xyz_le, chords)
            on_plane = self._seam is not None or on_plane[root] & ~np.all(on_plane)
            return on_plane & (span_y != 0)  # Not where the section is vertical

        cut = hold(
            decide,
            stack_attribute(self.xsecs, "xyz_le"),
            stack_attribute(self.xsecs, "chord"),
            directions[section, 1],
            message=f"whether the root of the wing '{self.name}' lies on the plane of symmetry, where its skin meets its "
            "mirror image",
        )
        if np.library_of(cut) is None and not cut:
            return None
        return at_root, int(root), cut, self._span_sign() * directions[section]

    def _skin_frames(
        self, frames: tuple | None = None, span_directions: tuple | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # `_frames_of_numbers()` repeats this for a wing of plain numbers: a change here goes there too
        """
        The leading edges and the axes xg, yg, zg of the cross-sections for the skin, the closed body that `mesh_body()`,
        `volume()`, `signed_distance()` and `closed_surface()` describe: those of `_compute_frames()` (or `frames`), but
        at the root of a symmetric wing on the plane of symmetry (within 0.1% of its largest chord, as in
        `_get_bodies()`), the cross-section is cut by that plane: each of its points moves along the span of the section
        next to it onto y = 0, where it meets its mirror image. Its frame is still twisted about that span, as the
        analyses and AVL twist it; the axes xg and zg are those of the frame, so moved, and yg is the plane's normal.
        (So are the cross-sections between the root and the first section with a span, and the middle of a body of
        `_get_bodies()`.) Where this depends on unknowns of an `Opti`, it is decided at their initial guess; where JAX
        traces the geometry, by a formula. `span_directions`: what `_get_span_directions()` gives, if the caller has it.
        """
        xyz_le = stack_attribute(self.xsecs, "xyz_le")
        directions = self._get_span_directions() if span_directions is None else span_directions
        xg, yg, zg = self._compute_frames(span_directions=directions) if frames is None else frames
        xyz_le, xg, yg, zg = self._with_carried_planes(xyz_le, xg, yg, zg)
        root_cut = self._root_cut(directions)
        if root_cut is None:
            return xyz_le, xg, yg, zg
        at_root, root, cut, span = root_cut
        if self._seam is None:  # The root's frame is an end's, twisted about the span there (of a curve: its tangent)
            x_root, z_root, span = xg, zg, yg[root]
        else:  # The middle of a body from tip to tip: as the frame of its right half's root
            x_root, z_root = _twist_axes(0 * yg + span, stack_attribute(self.xsecs, "twist_deg"), self._x_axis)

        def onto_plane(vectors):  # (..., xyz)
            return (vectors - vectors[..., 1:2] * (span / nonzero(span[1]))[None, :]) * np.array([1.0, 0.0, 1.0])

        normal = 0 * yg + np.array([[0.0, 1.0, 0.0]])
        if np.library_of(cut) is not None:  # Traced by JAX: a formula
            at_root = at_root[:, None] & cut
            on_plane = [onto_plane(v) for v in (xyz_le, x_root, z_root)]
            return (
                np.where(at_root, on_plane[0], xyz_le),
                np.where(at_root, on_plane[1], xg),
                np.where(at_root, normal, yg),
                np.where(at_root, on_plane[2], zg),
            )
        start, stop = np.flatnonzero(at_root)[[0, -1]] + [0, 1]  # These rows are cut

        def rows(vectors, cut):
            return np.concatenate([vectors[:start], cut, vectors[stop:]], axis=0)

        moved = onto_plane(np.stack([xyz_le[start:stop], x_root[start:stop], z_root[start:stop]]))  # At once
        return rows(xyz_le, moved[0]), rows(xg, moved[1]), rows(yg, normal[start:stop]), rows(zg, moved[2])

    def _with_carried_planes(self, xyz_le, xg, yg, zg) -> tuple:
        """
        The leading edges and the axes xg, yg, zg of the cross-sections for the skin, of their frames (xg, yg, zg), but
        those of the cross-sections that carry a plane of their own (`WingXSec._skin_plane`, as the pieces of
        `subdivide_sections()` cut beside a kink or at a root that the plane of symmetry cuts): the leading edge moved by
        its first row, and xg, zg its second and third, in the terms of the frame's axes; yg the normal of that plane.
        """
        planes = [xsec._skin_plane for xsec in self.xsecs]
        if all(p is None for p in planes):
            return xyz_le, xg, yg, zg
        n, rank = len(planes), len(np.shape(xg))
        carries = onp.reshape(onp.array([p is not None for p in planes]), (n,) + (1,) * (rank - 1))
        like = next(p for p in planes if p is not None)
        no_plane = _NO_PLANE.reshape((3, 3) + (1,) * (len(np.shape(like)) - 2)) + 0 * like  # Its batch axes
        stacked = np.stack([no_plane if p is None else p for p in planes])  # (xsec, row, axis, ...)
        axes = (xg, yg, zg)

        def row(m):
            return sum(stacked[:, m, k][..., None] * axes[k] for k in range(3))

        offset, x_axes, z_axes = (row(m) for m in range(3))
        normals = _cross(z_axes, x_axes)
        normals = normals / nonzero(square_root(np.sum(normals**2, axis=-1, keepdims=True)))
        return (
            np.where(carries, xyz_le + offset, xyz_le),
            np.where(carries, x_axes, xg),
            np.where(carries, normals, yg),
            np.where(carries, z_axes, zg),
        )

    def _frames_of_numbers(self, xyz_le: onp.ndarray, twist: onp.ndarray, chords: onp.ndarray | None = None) -> tuple | None:
        """
        `_get_span_directions()` and `_compute_frames()`, and with `chords` `_skin_frames()`, as `_skin_geometry()` gives
        them, for a wing of numbers: from NumPy arrays of its leading edges, twists and chords (as `stack_attribute()`
        gives them), not turned by a frame (`_x_axis`). The same operations, in NumPy alone, with nothing to hold and
        each input stacked once: so the same numbers to the bit, and the same decisions, in a third of the calls. None
        where those raise (no span), for fewer than 2 cross-sections, and for a turned wing.
        """
        n = len(xyz_le)
        if n < 2 or self._x_axis is not None:
            return None
        vectors = xyz_le[1:] - xyz_le[:-1]
        has_span = ~(onp.add.reduce(vectors[:, 1:] ** 2, axis=1) <= 1e-16)  # (`numpy.sum()`)
        if not has_span.any():
            return None
        vectors = vectors * _YZ  # `_project_on_span_plane()`
        squares = onp.add.reduce(vectors**2, axis=1, keepdims=True)
        zero = squares == 0
        norms = onp.where(zero, 0, onp.where(zero, 1, squares) ** 0.5)  # `square_root()`
        directions = onp.where(has_span[:, None] & (norms > 0), vectors / onp.where(norms == 0, 1, norms), _Y_AXIS)
        sections = onp.flatnonzero(has_span)
        after = onp.searchsorted(sections, onp.arange(n))
        before = sections[onp.maximum(after - 1, 0)]
        after = sections[onp.minimum(after, len(sections) - 1)]
        yg = (directions[before] + directions[after]) / 2
        cosines = onp.sqrt(onp.add.reduce(yg * yg, axis=1, keepdims=True))  # `numpy.linalg.norm()`
        sign = self._span_sign_given
        if sign is None:  # `_span_sign()`
            extent = xyz_le[-1] - xyz_le[0]
            y_or_z = extent[2] if extent[1] == 0 else extent[1]
            sign = -1.0 if y_or_z < 0 else 1.0
        yg = sign * yg / cosines
        xg, zg = _twist_axes_of_numbers(yg, twist)
        frames = (xg, yg, zg / cosines)
        zg = frames[2]
        if chords is None:
            return (directions, has_span), frames
        skin = self._with_carried_planes(xyz_le, *frames)
        if self.symmetric or self._seam is not None:  # `_root_cut()`, its decision of numbers
            on_planes = _lies_on_plane_of_symmetry(xyz_le, chords)  # `_root_is_last()`, `_root_cut()`
            if self._seam is not None:  # The cross-sections cut, start:stop, as `_root_cut()` gives them
                root, section = self._seam, sections[sections >= self._seam][0]
                start, stop = int(root), int(section) + 1  # (an int, as `_root_cut()` gives it)
            elif on_planes[-1] and not on_planes[0]:
                root, section = n - 1, sections[-1]
                start, stop = section + 1, n
            else:
                root, section = 0, sections[0]
                start, stop = 0, section + 1
            on_plane = self._seam is not None or on_planes[root] & ~on_planes.all()
            if on_plane & (directions[section, 1] != 0):  # Cut: as `_skin_frames()` does it
                if self._seam is None:
                    x_root, z_root, span = skin[1], skin[3], skin[2][root]
                else:
                    span = sign * directions[section]
                    x_root, z_root = _twist_axes_of_numbers(0 * yg + span, twist)
                moved = onp.array([skin[0][start:stop], x_root[start:stop], z_root[start:stop]])  # (`numpy.stack()`)
                moved = (moved - moved[..., 1:2] * (span / onp.where(span[1] == 0, 1, span[1]))[None, :]) * _XZ
                normal = 0 * yg[start:stop] + _NORMAL
                skin = tuple(
                    onp.concatenate([rows[:start], cut, rows[stop:]], axis=0)
                    for rows, cut in zip(skin, (moved[0], moved[1], normal, moved[2]))
                )
        return (directions, has_span), frames, skin

    def _check_folds(
        self, what: str, error: bool = True, frames=None, coordinates=None, span_directions=None, kept=None, dets=None
    ) -> None:
        """
        Raise a `ValueError` (or with `error=False`, warn) where the skin folds over, saying that `what` follows:
        beside a kink in dihedral, the planes of the cross-sections bisect the kink, and where a section is shorter
        than the airfoil reaches into the kink (about its half thickness), its surface runs backward on the inside.
        For a smooth loft, on its straight pieces. `frames` (the skin's, from `_skin_frames()`) and `coordinates`
        (of the airfoils, corresponding, as from `_outline_coordinates()`), if the caller has them. Decided on the
        values of the geometry, in NumPy: for unknowns of an `Opti`, at their initial guess (it warns after a solve if
        the answer changed); where JAX traces it, not at all. `kept`: the key of `_skin_geometry()` that gave the frames
        from `_cached()`, under which the answer is kept too, for the airfoils' points of `_cached()`.
        """
        if self.loft == "smooth" or self._curve is not None:
            from aerosandbox.geometry._loft import PIECES

            if self._curve is None:  # (Of numbers, kept where it doesn't fold, as the pieces take long to make)
                key = _numbers_key(self)
                if key is not None and _kept(("no folds", key)):
                    return None
                if not self.subdivide_sections(PIECES)._check_folds_of_pieces(what, error, self.name, PIECES) and key:
                    _keep(("no folds", key), True)
                return None
            self._check_folds_of_pieces(what, error, self.name, PIECES, frames, coordinates, span_directions)
            return None
        self._check_folds_of_pieces(what, error, self.name, 1, frames, coordinates, span_directions, kept, dets)
        return None

    def _check_folds_of_pieces(
        self, what: str, error: bool, name: str, per_section: int, frames=None, coordinates=None, span_directions=None,
        kept=None, dets=None,
    ) -> bool:
        """
        Do what `_check_folds()` does, on this straight loft, whose sections are `per_section` of those named; whether
        it folds.
        """
        directions, has_span = self._get_span_directions() if span_directions is None else span_directions
        frames = self._skin_frames(span_directions=(directions, has_span)) if frames is None else frames
        coordinates = self._outline_coordinates() if coordinates is None else coordinates
        arrays = (frames[0], frames[1], frames[3], directions, stack_attribute(self.xsecs, "chord"))
        if not isinstance(coordinates, list) or not np.is_number(coordinates):  # As of Kulfan airfoils of unknowns
            arrays = (*arrays, np.stack(list(coordinates)))
            coordinates = list(onp.asarray(np.get_value(arrays[-1]), dtype=float))
        numbers = all(np.library_of(a) is None for a in arrays)
        values = [onp.asarray(a if numbers else np.get_value(a), dtype=float) for a in arrays[:5]] + [coordinates]
        if not numbers and any(onp.isnan(onp.sum(v)) for v in values[:5] + coordinates[:1]):  # Traced by JAX
            return False

        def decide(*values):  # The section that folds most, or -1
            points = values[5] if len(values) > 5 else coordinates
            if onp.all(_cannot_fold(has_span, *values[:5], points, dets if numbers else None)):  # Most: without margins
                return -1
            margins = _fold_margins(has_span, *values[:5], points)
            return int(onp.nanargmin(margins)) if onp.nanmin(margins) <= 0 else -1

        if numbers:  # Nothing to hold. With `kept` (frames of numbers seen before), kept for the points of `_cached()`
            key = None
            if kept is not None and all(isinstance(c, onp.ndarray) and not c.flags.writeable for c in coordinates):
                key = ("folds", kept, *map(id, coordinates))
            known = None if key is None else _kept(key)
            if known is not None and all(a is b for a, b in zip(known[0], coordinates)):
                folded = known[1]
            else:
                folded = decide(*values)
                if key is not None:
                    _keep(key, (list(coordinates), folded))
        else:
            folded = hold(decide, *arrays, message=f"whether the skin of the wing '{name}' folds over")
        if folded < 0:
            return False
        margin = _fold_margins(has_span, *values)[folded]
        length = onp.sum((values[0][folded + 1] - values[0][folded]) * values[3][folded])
        i = folded // per_section
        root_cut = self._root_cut((directions, has_span))
        at_root = None if root_cut is None or not np.get_value(root_cut[2]) else onp.asarray(root_cut[0], dtype=bool)
        if at_root is not None and (at_root[folded] or at_root[folded + 1]):  # Where its halves meet
            d = values[3][folded]
            turn = onp.degrees(onp.arccos(onp.clip(d[1] ** 2 - d[2] ** 2, -1, 1)))  # From its mirror image's to its own
            message = (
                f"The skin of the wing '{name}' folds over in section {i} (between cross-sections {i} and {i + 1}), "
                f"so {what}: at its root, where its two halves meet on the plane of symmetry, its dihedral turns by "
                f"{turn:.3g} degrees, and the section is shorter than the airfoil reaches into that kink (about half "
                "its thickness, more with twist), so its surface runs backward on the inside. Make that section "
                "longer or the dihedral at the root smaller, or move the root off the plane of symmetry (by more than "
                "0.1% of the largest chord), so that the halves are apart."
            )
        elif per_section > 1:  # Of a smooth loft: the bend of its curve, in the user's own sections
            d = values[3][max(folded - 1, 0) : folded + 2]
            turn = onp.degrees(onp.arccos(onp.clip(onp.sum(d[0] * d[-1]), -1, 1)))
            message = (
                f"The skin of the smooth wing '{name}' folds over in section {i} (between cross-sections {i} and "
                f"{i + 1}), so {what}: its curve turns there by {turn:.3g} degrees within {length * len(d):.3g} m of "
                f"span, tighter than the airfoil reaches into the bend (about half its thickness, more with twist), so "
                "its surface runs backward on the inside. Make the bend gentler: the cross-sections around it farther "
                f"apart or their dihedral closer, or `crease=True` at cross-section {i} or {i + 1}, so that the curve "
                "has a kink there (whose planes bisect it) and is straight beside it."
            )
        else:
            message = (
                f"The skin of the wing '{name}' folds over in section {i} (between cross-sections {i} and {i + 1}), "
                f"so {what}. Beside a kink in dihedral, the planes of the cross-sections bisect the kink; where a "
                "section is shorter than the airfoil reaches into the kink (about half its thickness, more with "
                f"twist), its surface runs backward on the inside: its shortest line across those planes is {margin:.3g} "
                f"times its length (1 for parallel planes). Make the section longer than about "
                f"{length * (1 - margin):.3g} m (it is {length:.3g} m), or the kink gentler, or leave out the "
                "cross-section between two kinks."
            )
        if error:
            raise ValueError(message)
        import warnings

        warnings.warn(message, stacklevel=_user_stacklevel())
        return True

    def _check_coordinates(self) -> None:
        """Where a cross-section's airfoil has no coordinates (nor parameters), its error, which names the wing too."""
        for xsec in self.xsecs:
            airfoil = xsec.airfoil
            if isinstance(airfoil, KulfanAirfoil) or getattr(airfoil, "_sum_chart", None) is not None:
                continue
            try:
                airfoil._known_coordinates()
            except ValueError as error:
                raise type(error)(str(error).replace(
                    f"Airfoil '{airfoil.name}'", f"The airfoil '{airfoil.name}' of the wing '{self.name}'", 1
                )) from None

    def _charts(self) -> list:
        """
        The chart of each cross-section's airfoil (`aerosandbox.geometry._chart`), which the skin joins at the same x/c;
        a `ValueError` where a section with a span joins two different airfoils and a side of one turns back in x, so
        that it has no x/c.
        """
        from aerosandbox.geometry._chart import chart_of

        self._check_coordinates()
        airfoils = [xsec.airfoil for xsec in self.xsecs]
        known: dict[int, Any] = {}
        charts = [known[id(a)] if id(a) in known else known.setdefault(id(a), chart_of(a)) for a in airfoils]
        for i, (a, b) in enumerate(zip(charts[:-1], charts[1:])):
            if a is b or not (a.turns_back or b.turns_back) or not self._section_has_span(i):
                continue
            if a.key() is not None and a.key() == b.key():
                continue
            j = i if a.turns_back else i + 1
            raise ValueError(
                f"The wing '{self.name}' joins different airfoils between cross-sections {i} and {i + 1}, at the same "
                f"x/c of each, but the {charts[j].turns_back} side of the airfoil '{charts[j].name}' (of cross-section "
                f"{j}) turns back in x, so it has no x/c. Fit it as a Kulfan airfoil (`airfoil.to_kulfan_airfoil()`), "
                "or give it points that run from the leading edge to the trailing edge, or use one airfoil for all "
                "cross-sections."
            )
        return charts

    def _one_airfoil(self) -> tuple:
        """
        (the airfoil, its key) if all cross-sections have the same airfoil (the same object, or the same numbers); else
        (None, the key of each cross-section's airfoil, None where it is not of numbers).
        """
        airfoils = [xsec.airfoil for xsec in self.xsecs]
        if all(airfoil is airfoils[0] for airfoil in airfoils):
            return airfoils[0], _airfoil_key(airfoils[0])
        known: dict[int, tuple | None] = {}  # By the airfoil: one that several cross-sections share, once
        keys = [known[id(a)] if id(a) in known else known.setdefault(id(a), _airfoil_key(a)) for a in airfoils]
        if keys[0] is not None and keys.count(keys[0]) == len(keys):
            return airfoils[0], keys[0]
        return None, keys

    def _joined(self, what: str, compute: Callable, keys: list) -> Any:
        """
        `compute(charts)` of the wing's airfoils' charts (`_charts()`), kept by their keys while they are numbers, its
        arrays read-only (as those of `_cached()`), where no side of them turns back in x (else `_charts()` decides again
        whether they are joined, by the sections' spans).
        """
        key = None if any(k is None for k in keys) else (what, *keys)
        kept = None if key is None else _kept(key)
        if kept is not None:
            return kept
        charts = self._charts()
        value = compute(charts)
        if key is not None and not any(c.turns_back for c in charts):
            for array in (a for part in value for a in (part if isinstance(part, list) else [part])):
                if isinstance(array, onp.ndarray):
                    array.setflags(write=False)
            _keep(key, value)
        return value

    def _outline_coordinates(self, one_airfoil: tuple | None = None) -> list:
        """
        The points (x/c, z/c) of the airfoils that the skin joins, an array (point, 2) for each cross-section, which
        correspond from one cross-section to the next, at the same x/c of each side (see `aerosandbox.geometry._chart`):
        those of the airfoil, if all cross-sections have the same; else each airfoil's curve at the union of their
        points' x/c, so each keeps its own points exactly, and airfoils of the same sampling (NACA, Kulfan) join point by
        point. Kept while they are numbers (see `_cached()`). `one_airfoil`: `_one_airfoil()`, if the caller has it.
        """
        airfoil, key = self._one_airfoil() if one_airfoil is None else one_airfoil
        if airfoil is not None:

            def compute():
                if airfoil.coordinates is None:
                    self._check_coordinates()
                return airfoil.coordinates

            return [_cached(None if key is None else ("points", key), compute)] * len(self.xsecs)  # (Its points once)
        from aerosandbox.geometry._chart import outlines

        def joined(charts):
            parts = outlines(charts)
            return [onp.array(p, dtype=float) for p in parts] if np.is_number(parts) else parts

        return list(self._joined("joined", joined, key))

    def _outline_samples(self, one_airfoil: tuple | None = None) -> tuple[list, Any]:
        """
        For integrals over the airfoils' curves, at the same x/c (`_chart.samples()`): for each cross-section, an array
        (4, node) of x/c, z/c and their derivatives along the outline (the same array for the same airfoil), and the
        weights of the nodes. Kept while they are numbers (see `_cached()`). `one_airfoil`: `_one_airfoil()`, if the caller has it.
        """
        from aerosandbox.geometry._chart import chart_of, samples

        self._check_coordinates()

        def compute(charts):
            parts, w = samples(charts)
            if np.is_number(parts):
                return [onp.array(onp.stack(p), dtype=float) for p in parts], w
            return [np.stack(p) for p in parts], w

        airfoil, key = self._one_airfoil() if one_airfoil is None else one_airfoil
        if airfoil is None:
            parts, w = self._joined("samples", compute, key)
            return list(parts), w
        if key is None:
            (s,), w = compute([chart_of(airfoil)])
            return [s] * len(self.xsecs), w
        kept = _kept(("samples", key))
        if kept is None:
            kept = compute([chart_of(airfoil)])
            for array in (*kept[0], kept[1]):
                array.setflags(write=False)
            _keep(("samples", key), kept)
        return kept[0] * len(self.xsecs), kept[1]

    def _skin_outlines(
        self, cut: bool = True, coordinates: list | None = None, geometry: tuple | None = None
    ) -> tuple[np.ndarray, tuple]:
        """
        The points of the airfoils on the skin (see `_skin_frames()`, and `_outline_coordinates()` for which), (point,
        xsec, xyz), and the skin's frames, as `_skin_frames()` gives them (see `_skin_geometry()`). (Without `cut`, the
        root's frame as the analyses see it.) `coordinates` and `geometry`: `_outline_coordinates()` and
        `_skin_geometry()`, if the caller has them.
        """
        coordinates = self._outline_coordinates() if coordinates is None else coordinates
        _, frames, skin_frames, _ = self._skin_geometry() if geometry is None else geometry
        frames = skin_frames if cut else (stack_attribute(self.xsecs, "xyz_le"), *frames)
        x, z = (np.stack([c[:, i] for c in coordinates], axis=1) for i in (0, 1))
        return self._skin_points(x, z, frames), frames

    def _skin_geometry(self) -> tuple:
        """
        `_get_span_directions()`, `_compute_frames()` and `_skin_frames()`, computed once (of numbers, at once by
        `_frames_of_numbers()`), and the key under which a
        wing of numbers keeps them (`_cached()`, as one array that these are views of) if they came from there, else
        None. The key is what these read: the bytes of the leading edges, twists and chords, and the wing's flags.
        """

        def compute(numbers: bool = True) -> tuple:
            computed = self._frames_of_numbers(*inputs) if numbers else None
            if computed is not None:
                return computed
            directions = self._get_span_directions()
            frames = self._compute_frames(span_directions=directions)
            return directions, frames, self._skin_frames(frames, directions)

        inputs = [stack_attribute(self.xsecs, name) for name in ("xyz_le", "twist_deg", "chord")]
        flags = (self._x_axis, self._span_sign_given, *(xsec._skin_plane for xsec in self.xsecs))
        if not all(type(a) is onp.ndarray for a in inputs) or not all(
            x is None or type(x) is float or type(x) is onp.ndarray for x in flags
        ):  # Unknowns of an `Opti`, tensors, traced
            return *compute(False), None
        key = ("skin geometry", self.symmetric, self._seam, *(
            None if x is None else (x.dtype.str, x.shape, x.tobytes()) if type(x) is onp.ndarray else x
            for x in (*inputs, *flags)
        ))
        n, parts = len(self.xsecs), []

        def packed():
            parts.append(compute())
            (directions, has_span), frames, skin_frames = parts[0]
            return onp.concatenate([a.ravel() for a in (directions, has_span, *frames, *skin_frames)])

        values = _cached(key, packed)
        if parts:  # Just computed: as `compute()` gave them
            return *parts[0], None
        ends = onp.cumsum([0, 3 * (n - 1), n - 1] + [3 * n] * 7)
        directions, has_span, *axes = (values[a:b] for a, b in zip(ends[:-1], ends[1:]))
        axes = [a.reshape(n, 3) for a in axes]
        return (directions.reshape(-1, 3), has_span == 1), tuple(axes[:3]), tuple(axes[3:]), key

    def _skin_points(self, x_nondim, z_nondim=0, frames: tuple | None = None) -> np.ndarray:
        """Compute points in the planes of the cross-sections, as `_compute_points()`, for the skin (see
        `_skin_frames()`, or its `frames`)."""
        xyz_le, xg, _, zg = self._skin_frames() if frames is None else frames
        chords = stack_attribute(self.xsecs, "chord")
        return xyz_le + (
            (x_nondim * chords)[..., None] * xg + (z_nondim * chords)[..., None] * zg
        )

    def _skin_samples(self, samples: list, frames: tuple) -> tuple[np.ndarray, np.ndarray]:
        """
        The points of the airfoils' curves on the skin at the nodes of `_outline_samples()` (its `samples`), and their
        derivatives along the outline, each (node, xsec, xyz), in the skin's `frames` (see `_skin_frames()`).
        """
        return _curves_on_skin(samples, frames, stack_attribute(self.xsecs, "chord"))

    def _volume_moments(self, samples: list, weights, frames: tuple, origin, xsecs: slice = slice(None)) -> tuple:
        """
        `volume_moments` of `_mass_properties_of_loft()`: of the straight loft of the airfoils' curves (`samples` and
        `weights` of `_outline_samples()`, of the cross-sections `xsecs`) in the skin's `frames`, relative to `origin`.
        From factors of the curves where they are numbers (`_loft_integrals_by_moments()`), else by their formulas.
        """
        chords = stack_attribute(self.xsecs, "chord")[xsecs]
        if np.is_number(samples):
            return _loft_integrals_by_moments(samples, weights, frames, chords, origin)
        return _loft_integrals_of_samples(*_curves_on_skin(samples, frames, chords), weights, origin)

    def _compute_xyz_of_WingXSec(self, index, x_nondim, z_nondim):
        """Compute a point on a cross-section, in geometry axes. See `_compute_points()` for all of them at once."""
        return self._compute_points(x_nondim, z_nondim)[index]

    def _has_two_halves(self):
        """
        Return whether a wing with `symmetric=False` runs from one side of the airplane to the other.

        In an optimization, the answer comes from the initial guess, and holds while the optimizer moves the geometry,
        as for `_span_sign()` (Peter Sharpe's rule, 2026-12-27): a switch between the two answers would make the results
        jump.

        Returns
        -------
        bool | Array
            False for a wing with `symmetric=True`. For arrays that JAX traces, which have no values yet, an array.
            Analyses then use formulas for both cases, whose moments can differ from those of a known answer by up to
            about 1%.
        """
        if self.symmetric:
            return False
        if self._has_two_halves_given is not None:
            return self._has_two_halves_given
        # Below a small negative number, so that a fin with rounding errors in y has one half
        product = self.xsecs[0].xyz_le[1] * self.xsecs[-1].xyz_le[1]
        crosses = product < -1e-16
        known = np.known_value(crosses)
        if known is None and varies_in_batch(crosses):
            raise NotImplementedError(
                f"The wing '{self.name}' crosses y = 0 in some airplanes of this batch, but not in others. "
                "Analyze these in separate batches, or in a loop."
            )
        if known is not None:
            return bool(known)
        two_halves = hold(
            lambda y0, y1: y0 * y1 < -1e-16,
            self.xsecs[0].xyz_le[1],
            self.xsecs[-1].xyz_le[1],
            message=f"whether the wing '{self.name}' runs from one side of the airplane to the other",
        )
        return bool(np.all(two_halves)) if np.library_of(two_halves) is None else two_halves

    def _get_roots_and_tips(self, values: np.ndarray) -> list[tuple]:
        """
        From a value at each cross-section, such as the chord, get those at the root and the tip.

        Parameters
        ----------
        values : np.ndarray
            A value for each cross-section, or a row of several.

        Returns
        -------
        list[tuple]
            A pair of values, at the root and at the tip, for each half of the wing. A wing with
            `symmetric=False` that runs from one side of the airplane to the other has two halves, which
            meet where it crosses the XZ plane: each half's root is interpolated within its section that
            reaches the plane (so where a value steps on the plane, each half has its own), which is
            decided at the initial guess of an optimization and held, as `_has_two_halves()`, so that the
            root is a smooth function of the geometry. Any other wing has one, from its first to its last
            cross-section, or from the last, for a symmetric wing of which only the last one lies on the plane
            of symmetry (`_root_is_last()`). (If this depends on optimization variables, there are always two,
            which are equal in the second case.)
        """
        first, last = values[0], values[-1]
        has_two_halves = self._has_two_halves()
        if has_two_halves is False:
            is_last = self._root_is_last()
            if np.library_of(is_last) is None:
                return [(last, first)] if is_last else [(first, last)]
            return [((1 - is_last) * first + is_last * last, is_last * first + (1 - is_last) * last)]

        def decide(y):  # 1 for the first section that reaches the plane from the first end, and from the last
            a, b = y[:-1], y[1:]
            reaches = np.where(a * b <= 0, 1.0, 0.0)
            from_ends = []
            for near, order in ((a, range(len(y) - 1)), (b, reversed(range(len(y) - 1)))):
                chosen, before = [0.0] * (len(y) - 1), 1.0
                for i in order:  # Of nonzero length, since `near` is not 0 there
                    chosen[i] = before * reaches[i] * np.where(near[i] != 0, 1.0, 0.0)
                    before = before * (1 - chosen[i])
                from_ends.append(np.stack(chosen))
            return np.stack(from_ends)

        y = stack_attribute(self.xsecs, "xyz_le")[:, 1]
        a, b = y[:-1], y[1:]
        sections = hold(decide, y, message=f"in which sections the wing '{self.name}' crosses the XZ plane")
        fractions = a / nonzero(a - b)
        first_root, last_root = (
            (weights * (1 - fractions)) @ values[:-1] + (weights * fractions) @ values[1:] for weights in sections
        )

        if np.is_symbolic(has_two_halves):
            first_root = np.where(has_two_halves, first_root, first)
            last_root = np.where(has_two_halves, last_root, first)
            first = np.where(has_two_halves, first, last)
        return [(first_root, first), (last_root, last)]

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
        if self._x_axis is None:
            yz_a, yz_b = [self.xsecs[i].xyz_le[1:] for i in (index, index + 1)]
        else:  # Across the turned chord
            yz_a = 0 * self.xsecs[index].xyz_le
            yz_b = self._project_on_span_plane(
                self.xsecs[index + 1].xyz_le - self.xsecs[index].xyz_le
            )
        if np.sum((np.get_value(yz_b) - np.get_value(yz_a)) ** 2) > 1e-16:
            return True  # What differs at the initial guess is not the same expression
        known = np.known_value(yz_b - yz_a)
        if known is None and varies_in_batch(np.sum((yz_b - yz_a) ** 2) <= 1e-16):
            raise NotImplementedError(
                f"Section {index} of the wing '{self.name}' has a span in some airplanes of this batch, but not in "
                "others. Analyze these in separate batches, or in a loop."
            )
        return known is None or not np.sum(known**2) <= 1e-16

    def _get_span_directions(self, vectors: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        # `_frames_of_numbers()` repeats this for a wing of plain numbers: a change here goes there too
        """
        Return the direction of each section in the YZ plane, as unit vectors, and whether each one has a span.

        A section without a span gets the direction of the y-axis. With `vectors` (section, 3), the directions of
        these instead of the sections' own (from leading edge to leading edge).
        """
        xyz_le = stack_attribute(self.xsecs, "xyz_le")
        if self._x_axis is None and np.is_number(xyz_le):  # As `_section_has_span()` does, for all at once
            has_span = ~(onp.sum((xyz_le[1:, 1:] - xyz_le[:-1, 1:]) ** 2, axis=1) <= 1e-16)
        else:
            has_span = np.array(
                [self._section_has_span(i) for i in range(len(self.xsecs) - 1)], dtype=bool
            )
        if len(self.xsecs) and not np.any(has_span):
            raise ValueError(
                f"Wing '{self.name}' has no span: its cross-sections must differ in y or z."
            )
        vectors = self._project_on_span_plane(
            xyz_le[1:] - xyz_le[:-1] if vectors is None else vectors
        )
        # One formula for all: in a batch of `vmap()`, a section can have a span in some airplanes only
        norms = square_root(np.sum(vectors**2, axis=1, keepdims=True))  # A norm's slope is NaN at 0 in JAX
        has_length = has_span[:, None] & (norms > 0)
        vectors = np.where(has_length, vectors / nonzero(norms), np.array([[0, 1, 0]]))
        return vectors, has_span

    def _compute_frames(
        self, tangents: Sequence[np.ndarray] | None = None, span_directions: tuple | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # `_frames_of_numbers()` repeats this for a wing of plain numbers: a change here goes there too
        """
        Compute the local reference frames of all cross-sections.

        With `tangents`, the span directions (section, 3) at the end and at the start of each section (of a smooth
        loft's curve, from `_get_span_directions()`), instead of their straight directions. `span_directions`: what
        `_get_span_directions()` gives, if the caller has it.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            The axes xg_local, yg_local, and zg_local, in geometry axes. Each is an array with a row for each
            cross-section. All are unit vectors, but where the dihedral changes, zg_local is longer, so that the sections
            on both sides have the thickness of their airfoils.
        """
        if tangents is None and span_directions is None and self._x_axis is None:  # Of numbers: at once, as below
            xyz_le, twist = stack_attribute(self.xsecs, "xyz_le"), stack_attribute(self.xsecs, "twist_deg")
            if type(xyz_le) is onp.ndarray and type(twist) is onp.ndarray and np.is_number(self._span_sign_given):
                computed = self._frames_of_numbers(xyz_le, twist)
                if computed is not None:
                    return computed[1]
        directions, has_span = self._get_span_directions() if span_directions is None else span_directions

        ### Each cross-section halves the angle between the last section before it and the first one after it with a span
        sections = np.flatnonzero(has_span)
        after = np.searchsorted(sections, np.arange(len(self.xsecs)))
        before = sections[np.maximum(after - 1, 0)]
        after = sections[np.minimum(after, len(sections) - 1)]
        if tangents is None:
            yg = (directions[before] + directions[after]) / 2
        else:  # At an end, there is one side
            index = np.arange(len(self.xsecs))
            ending, starting = tangents
            yg = (
                np.where((before < index)[:, None], ending[before], starting[after])
                + np.where((after >= index)[:, None], starting[after], ending[before])
            ) / 2
        cosines = np.linalg.norm(yg, axis=1, keepdims=True)  # Of half of that angle
        yg = self._span_sign() * yg / cosines

        xg, zg = _twist_axes(yg, stack_attribute(self.xsecs, "twist_deg"), self._x_axis)
        return xg, yg, zg / cosines

    def _compute_frame_of_WingXSec(
        self, index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute the local reference frame of a cross-section. See `_compute_frames()` for all of them at once."""
        return tuple(axis[index] for axis in self._compute_frames())

    def _compute_frames_of_sections(
        self,
        indices: np.ndarray,
        frames: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the local reference frames of some sections, which must have a span.

        Parameters
        ----------
        indices : np.ndarray
            Which sections. Section `i` lies between xsecs `i` and `i+1`.
        frames
            The result of `_compute_frames()`, if it is already known.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            The axes xg_local, yg_local, and zg_local, which are unit vectors in geometry axes. Each is an array with
            a row for each of these sections.
        """
        front = stack_attribute(self.xsecs, "xyz_le")
        back = self._compute_points(1, frames=frames)
        zg = np.cross(
            back[indices + 1] - front[indices], front[indices + 1] - back[indices]
        )
        zg = zg / np.linalg.norm(zg, axis=1, keepdims=True)

        quarter_chords = 0.75 * front + 0.25 * back
        yg = quarter_chords[indices + 1] - quarter_chords[indices]
        yg = self._project_on_span_plane(yg)
        sign = self._span_sign()
        yg, zg = sign * yg / np.linalg.norm(yg, axis=1, keepdims=True), sign * zg

        return np.cross(yg, zg), yg, zg

    def _span_sign(self):
        # `_frames_of_numbers()` repeats this for a wing of plain numbers: a change here goes there too
        """
        The sign of the wing's y-axis along the order of its cross-sections: 1 if the wing as a whole, from its first
        cross-section to its last, runs toward +y in its own axes (or, with no extent in y, toward +z, as a fin), else
        -1. The frames of its cross-sections and sections have their y-axes along the span from -y to +y (or upward),
        their z-axes up, and their twists positive nose-up, whatever the order. So a left wing, from root to tip or from
        tip to root, is the left half of a symmetric one, and a fin drawn downward is the same fin drawn upward. Where
        that direction passes through vertical, such as a fin whose cant passes 90 degrees, the frames of two such
        wings, one on either side, differ by a half-turn.

        In an optimization, the sign comes from the initial guess, and holds while the optimizer moves the geometry: the
        frames then keep turning with it, without a jump, through vertical too (Peter Sharpe's rule, 2026-12-27); the solve
        warns if the sign at the solution is the other one. Arrays
        that JAX traces have no values: for them, the sign follows the traced values, by a formula.

        A float, unless JAX traces the geometry.
        """
        if self._span_sign_given is not None:
            return self._span_sign_given
        if len(self.xsecs) < 2:
            return 1.0
        extent = self._project_on_span_plane(self.xsecs[-1].xyz_le - self.xsecs[0].xyz_le)
        y_or_z = np.where(extent[1] == 0, extent[2], extent[1])
        value = np.known_value(y_or_z)
        if value is not None:
            return -1.0 if value < 0 else 1.0
        sign = hold(
            lambda y_or_z: np.where(y_or_z < 0, -1.0, 1.0),
            y_or_z,
            message=f"which way the wing '{self.name}' runs along its span, from its first cross-section to its last",
        )
        return float(sign) if np.library_of(sign) is None else sign

    def _root_is_last(self) -> Scalar:
        # `_frames_of_numbers()` repeats this for a wing of plain numbers: a change here goes there too
        """
        1.0 if the root of a symmetric wing is its last cross-section, else 0.0 (also for a wing with `symmetric=False`).
        The root is the first cross-section, as in AeroSandbox 4, AVL and OpenVSP, but for one case: a symmetric wing of
        which only the last cross-section lies on the plane of symmetry, as one drawn from its tip to a root on y = 0
        (Peter Sharpe's ruling, 2027-01-02). A cross-section lies on the plane where the y of its leading edge (which
        twist turns about) is less than 0.1% of the largest chord from it: where `_root_cut()` cuts a root onto the plane,
        so that the halves meet. So a wing with a gap at its root, a winglet or a twin fin, in any lean, has its root at
        its first cross-section. Which way the cross-sections run is `_span_sign()`, another matter. In an optimization,
        the answer comes from the initial guess, and holds while the optimizer moves the geometry (Peter Sharpe's rule,
        2026-12-27). Arrays that JAX traces have no values: for them, a formula. A float, unless JAX traces the geometry.
        """
        if not self.symmetric or len(self.xsecs) < 2:
            return 0.0

        def decide(xyz_le, chords):
            on_plane = _lies_on_plane_of_symmetry(xyz_le, chords)  # As `_root_cut()` decides it
            return np.where(on_plane[-1] & ~on_plane[0], 1.0, 0.0)

        is_last = hold(
            decide,
            stack_attribute(self.xsecs, "xyz_le"),
            stack_attribute(self.xsecs, "chord"),
            message=f"which end of the wing '{self.name}' is its root: the last only if it alone lies on the plane of "
            "symmetry",
        )
        return float(is_last) if np.library_of(is_last) is None else is_last

    def _warn_if_root_is_far(self, what: str) -> None:
        """
        Warn, with the wing's name and the cure, where the root of a symmetric wing (`_root_is_last()`) is its first
        cross-section while its last is much nearer the plane of symmetry: by more than half the length from the first to
        the last along the quarter-chord line, as for a wing drawn from its tip with a gap at its root, whose root is then
        its tip. No winglet or fin that leans inward by less than 30 deg reaches it: its last is nearer by the sine of its
        lean times its length. `what` says what is taken at the first cross-section. Of numbers, and of an `Opti` at its
        initial guess (`np.get_value()`); arrays that JAX or PyTorch trace have no values here, and no warning.
        """
        if not self.symmetric or len(self.xsecs) < 2 or np.get_value(self._root_is_last()) == 1:
            return
        y_le = onp.abs(np.get_value(stack_attribute(self.xsecs, "xyz_le"))[[0, -1], 1])
        if not y_le[0] > y_le[1]:  # Drawn from the end nearer the plane, as most wings: nothing more to measure
            return
        points = np.get_value(self._compute_points(0.25))
        y = onp.abs(points[[0, -1], 1])
        length = onp.sum(onp.linalg.norm(onp.diff(points, axis=0), axis=1))
        if y[0] - y[1] > 0.5 * length:
            import warnings

            warnings.warn(
                f"The root of the symmetric wing '{self.name}' is its first cross-section, {y[0]:.3g} m from the plane "
                f"of symmetry, though its last is nearer ({y[1]:.3g} m): its tip, if the wing is drawn from its tip. "
                f"{what} Draw it from its root: give its `xsecs` in the other order.",
                stacklevel=_user_stacklevel(),
            )

    def _nearer_end_is_last(self) -> Scalar:
        """
        1.0 if the last cross-section of a symmetric wing is its end nearer the plane of symmetry, else 0.0 (also for a
        wing with `symmetric=False`): by the y of the leading edges (which twist turns about, so that an end drawn on the
        plane stays on it), the same end of the same wing drawn on either side, from either end. Where both are as near
        (to the rounding of the inputs), as for a vertical twin fin, the lower end, else the first. Not the root of the
        measures and loads (`_root_is_last()`), but where the wing is nearest its mirror image: the gap at the centerline
        (`_centerline_gap()`). In an optimization, decided at the initial
        guess and held (Peter Sharpe's rule, 2026-12-27). A float, unless JAX traces the geometry.
        """
        if not self.symmetric or len(self.xsecs) < 2:
            return 0.0

        def decide(xyz_le):
            nearer = np.abs(xyz_le[-1, 1]) - np.abs(xyz_le[0, 1])
            # The rounding of the inputs, such as of a fin turned to vertical by an angle or a placement (each operation
            # within an ulp of the largest coordinate), and not a tuned number
            rounding = 8 * onp.finfo(float).eps * np.max(np.abs(xyz_le))
            lower = xyz_le[-1, 2] - xyz_le[0, 2]
            return np.where(np.abs(nearer) <= rounding, np.where(lower < 0, 1.0, 0.0), np.where(nearer < 0, 1.0, 0.0))

        is_last = hold(
            decide,
            stack_attribute(self.xsecs, "xyz_le"),
            message=f"which end of the wing '{self.name}' is nearer the plane of symmetry",
        )
        return float(is_last) if np.library_of(is_last) is None else is_last

    def _centerline_gap(self) -> Scalar:
        """
        The gap between a symmetric wing and its mirror image: the distance from its end nearer the plane of symmetry
        (`_nearer_end_is_last()`) to the XZ plane, outward: the y of that end's leading edge, times the side of the wing
        (`_side()`); so exactly 0 for an end drawn on the plane, whatever its twist and dihedral. `span()` and `area()` add
        it with `include_centerline_distance=True`. A distance of the whole wing from the plane, it is the same whichever
        end is the root of the measures (`_root_is_last()`), and for the wing drawn on either side, from either end.
        Negative where the two halves overlap, and smooth where that end crosses y = 0 in an optimization (Peter Sharpe's
        rule, 2026-12-27: no minimum of |y| over the cross-sections, whose kink an optimizer would meet).
        """
        y = stack_attribute(self.xsecs, "xyz_le")[:, 1]
        is_last = self._nearer_end_is_last()  # Exactly 0 or 1, so this is y[0] or y[-1] to the last bit
        return self._side() * ((1 - is_last) * y[0] + is_last * y[-1])

    def _side(self) -> Scalar:
        """
        The side of the plane of symmetry that a symmetric wing is given on: -1.0 if the y of the leading edges of its ends
        add up to less than 0, as where its end farther from the plane has a negative y, else 1.0 (also for a wing with
        `symmetric=False`). Whichever end is nearer, so that it holds where a winglet's lean passes vertical. Decided at
        the initial guess of an optimization, and held. A float, unless JAX traces the geometry.
        """
        if not self.symmetric or len(self.xsecs) < 2:
            return 1.0
        y = stack_attribute(self.xsecs, "xyz_le")[:, 1]
        side = hold(
            lambda ends: np.where(ends < 0, -1.0, 1.0),
            y[0] + y[-1],
            message=f"on which side of the plane of symmetry the wing '{self.name}' lies",
        )
        return float(side) if np.library_of(side) is None else side

    def _is_turned_over(self) -> bool:
        """Whether the y-axis of the frames runs against the order of the cross-sections, for what needs a decision now,
        such as the order of the corners of faces: from the values of the geometry, as `np.get_value()` gives them."""
        return bool(np.get_value(self._span_sign()) < 0)

    def _project_on_span_plane(self, vectors: np.ndarray) -> np.ndarray:
        """The parts of vectors (..., 3) across the untwisted chord: their y and z, unless a frame turned the wing."""
        if self._x_axis is None:
            return vectors * np.array([0, 1, 1])
        x = self._x_axis
        return vectors - np.sum(vectors * x, axis=-1, keepdims=True) * x

    def _compute_frame_of_section(
        self, index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute the local reference frame of a section. See `_compute_frames_of_sections()` for several at once."""
        frames = self._compute_frames_of_sections(np.array([index]))
        return tuple(axis[0] for axis in frames)


def _loft_volumes(points, slopes, weights) -> np.ndarray:
    """
    The volume of each section of the straight loft between curves, exactly (to rounding): the curves at the nodes of
    a quadrature along them (node, xsec, xyz), their derivatives along the outline there (`slopes`, the same), and the
    nodes' weights (see `_chart.samples()`). By the divergence theorem, a third of the integral of dot(r, n) over its
    skin: on the ruled side between the curves A and B, at X = (1 - t) A + t B, det(X, X_s, X_t) integrates in t to
    -det(A, B, (A' + B') / 2); the flat outlines cancel between two sections.
    """
    p = points - points[:1, :1]  # Relative to a point of the wing, for small round-off
    a, b = p[:, :-1], p[:, 1:]
    middle = (slopes[:, :-1] + slopes[:, 1:]) / 2
    w = np.reshape(weights, (-1, 1))

    def det(x, y, z):
        return np.sum(x * _cross(y, z), axis=-1)

    sides = -np.sum(w * det(a, b, middle), axis=0)
    outlines = np.sum(w * det(p[:1], p, slopes), axis=0) / 2
    return np.abs(sides - outlines[:-1] + outlines[1:]) / 3


def _faceted_volumes(points) -> np.ndarray:
    """
    The volume of each section of the loft of polygons (point, xsec, xyz), with straight lines between their points
    and between the same points of two polygons, as `_loft_volumes()`: such as the faceted B-rep of
    `_cad.wing_surface()`, whose corners are the airfoils' points on the skin (`Wing._skin_outlines()`).
    """
    from aerosandbox.geometry._loft import EDGE_NODES, EDGE_WEIGHTS

    steps = np.concatenate([points[1:], points[:1]], axis=0) - points
    nodes = np.concatenate([points + s * steps for s in EDGE_NODES], axis=0)
    slopes = np.concatenate([steps] * len(EDGE_NODES), axis=0)
    return _loft_volumes(nodes, slopes, onp.repeat(EDGE_WEIGHTS, np.shape(points)[0]))


def _curves_on_skin(samples: list, frames: tuple, chords) -> tuple[np.ndarray, np.ndarray]:
    """The points (node, xsec, xyz) of the curves `samples` (as `Wing._outline_samples()` gives them) in these frames,
    and their derivatives along the outline."""
    x, z, dx, dz = (np.stack([s[k] for s in samples], axis=1) for k in range(4))
    xyz_le, xg, _, zg = frames
    return (
        xyz_le + (x * chords)[..., None] * xg + (z * chords)[..., None] * zg,
        (dx * chords)[..., None] * xg + (dz * chords)[..., None] * zg,
    )


def _loft_integrals_of_samples(points, slopes, weights, origin) -> tuple[list, Any]:
    """
    `_loft_integrals_by_moments()` in the library of the inputs: the integrals of 1, x, y, z, x^2, y^2, z^2, xy, yz, xz
    over the straight loft between curves given as in `_loft_volumes()`, relative to `origin`, of either sign, and the
    sum of the absolute values of the volume's terms. By the divergence theorem, that of a homogeneous f of degree d is
    the integral of f det(X, X_t, X_s) / (3 + d) over the skin: the ruled sides, and the flat ends, taken as fans from a
    point of each; all polynomials of at most degree 4 in t, exact by 3 Gauss points.
    """
    from aerosandbox.geometry._chart import TE_NODES, TE_WEIGHTS

    p = points - origin
    t = np.reshape(TE_NODES, (1, -1, 1, 1))
    w = np.reshape(weights, (-1, 1, 1)) * np.reshape(TE_WEIGHTS, (1, -1, 1))

    def integrals(start, start_slopes, end, end_slopes) -> list:  # Of the surfaces from `start` to `end` (node, ., xyz)
        s, e = start[:, None], end[:, None]
        x = (1 - t) * s + t * e
        x_s = (1 - t) * start_slopes[:, None] + t * end_slopes[:, None]
        g = np.sum(x * _cross(e - s + 0 * x, x_s), axis=-1)  # det(X, X_t, X_s): (node, t, section)
        c = [x[..., k] for k in range(3)]
        f = [1.0, *c, c[0] * c[0], c[1] * c[1], c[2] * c[2], c[0] * c[1], c[1] * c[2], c[0] * c[2]]
        return [np.sum(np.sum(w * value * g, axis=0), axis=0) / (3 + degree)
                for value, degree in zip(f, [0, 1, 1, 1, 2, 2, 2, 2, 2, 2])]

    sides = integrals(p[:, :-1], slopes[:, :-1], p[:, 1:], slopes[:, 1:])
    ends = p[:, [0, -1]]
    caps = integrals(ends, slopes[:, [0, -1]], 0 * ends + ends[:1], 0 * ends)
    values = [np.sum(side) + cap[1] - cap[0] for side, cap in zip(sides, caps)]
    return values, np.sum(np.abs(sides[0])) + np.sum(np.abs(caps[0]))


_CACHE: dict = {}  # Of `_cached()`: the most recently used last
_CACHE_SIZE = 256
_MOMENTS: dict = {}  # Of `_section_moments()` and `_box()`, by the ids of kept arrays (see `_keep()`)
_CACHE_LOCK = threading.Lock()  # Threads share `_CACHE` and `_MOMENTS`: their evictions go under it


def _keep(key, value) -> None:
    """Keep `value` in `_MOMENTS`, the oldest entry out where there are more than `_CACHE_SIZE`."""
    with _CACHE_LOCK:
        _MOMENTS[key] = value
        if len(_MOMENTS) > _CACHE_SIZE:
            _MOMENTS.pop(next(iter(_MOMENTS)), None)


def _kept(key):
    """What `_keep()` kept under `key` (None if nothing), now the most recently used."""
    with _CACHE_LOCK:
        value = _MOMENTS.pop(key, None)
        if value is not None:
            _MOMENTS[key] = value
    return value


def _cached(key, compute: Callable):
    """`compute()`, kept under `key` (None: not kept) for the next calls, as a read-only array."""
    if key is None:
        return compute()
    with _CACHE_LOCK:
        value = _CACHE.pop(key, None)
    if value is None:  # Computed outside the lock, so that threads don't wait on each other's splines
        value = onp.array(compute(), dtype=float)  # A copy: the airfoil's own points stay as they are
        value.flags.writeable = False  # (Not `setflags()`, which `torch.compile()` can't trace)
    with _CACHE_LOCK:
        _CACHE[key] = value
        if len(_CACHE) > _CACHE_SIZE:
            _CACHE.pop(next(iter(_CACHE)), None)
    return value


def _numbers_key(obj: AeroSandboxObject, visiting: frozenset = frozenset()) -> tuple | None:
    """What an object is, if all its numbers are real numbers of NumPy's double precision or integers (not unknowns of an
    `Opti`, tensors or traced), so that `_cached()` keeps what it gives exactly: its fixed parts (see `_to_tree()`) and the
    bytes of its numbers, of the objects in it alike; None otherwise, also where its fixed parts can't be hashed (a set)
    or it contains itself (`visiting`: the ids of the objects it is in)."""
    if id(obj) in visiting:
        return None
    numbers, fixed = _to_tree(obj)
    try:
        hash(fixed)
    except TypeError:
        return None
    keys = []
    for i in range(len(numbers)):  # (Not `for x in numbers`: after a graph break in it, `torch.compile()` of PyTorch
        x, key = numbers[i], None  # 2.16 can't read `x` for `type(x)` or `id(x)`)
        if isinstance(x, AeroSandboxObject):
            key = _numbers_key(x, visiting | {id(obj)})
        elif np.is_number(x) and ((x := onp.asarray(x)).dtype == onp.float64 or x.dtype.kind in "iu"):
            key = (x.dtype.str, x.shape, x.tobytes())
        if key is None:
            return None
        keys.append(key)
    return fixed, tuple(keys)


def _airfoil_key(airfoil) -> tuple | None:
    """What an airfoil's points depend on, if they are numbers (an `Airfoil`'s points, a `KulfanAirfoil`'s
    parameters; of a blend of a smooth loft, those of both and the fraction); None otherwise."""
    if isinstance(airfoil, _AirfoilOfLoft):
        keys = [_airfoil_key(a) for a in airfoil._airfoils]
        if None in keys or not np.is_number(airfoil._blend_fraction):
            return None
        return ("blend", *keys, onp.asarray(airfoil._blend_fraction, float).tobytes())
    if isinstance(airfoil, (_AirfoilOfCurve, _KulfanOfCurve)) and airfoil._sum_chart is not None:
        key = airfoil._sum_chart.key()
        return None if key is None else ("curve", key)
    if isinstance(airfoil, _DeflectedAirfoil):
        key = _airfoil_key(airfoil._undeflected)
        turns = [x for turn in airfoil._deflections for x in turn] + [airfoil._scale]
        if key is None or not np.is_number(turns):
            return None
        return ("deflected", key, onp.asarray(turns, float).tobytes())
    if type(airfoil) is Airfoil:
        values = (airfoil.coordinates,)
    elif type(airfoil) is KulfanAirfoil:
        values = (airfoil.upper_weights, airfoil.lower_weights, airfoil.leading_edge_weight, airfoil.TE_thickness,
                  airfoil.N1, airfoil.N2)
    else:
        return None
    if not all(x is not None and np.is_number(x) for x in values):
        return None
    return (type(airfoil).__name__,) + tuple((onp.shape(x), onp.asarray(x, float).tobytes()) for x in values)


# The 20 triples k < l < m of the 6 vectors of a section (the origin and the axes of both ends), and the permutations
_TRIPLES = [(k, l, m) for k in range(6) for l in range(k + 1, 6) for m in range(l + 1, 6)]
_PERMUTATIONS = [((0, 1, 2), 1), ((1, 2, 0), 1), ((2, 0, 1), 1), ((0, 2, 1), -1), ((2, 1, 0), -1), ((1, 0, 2), -1)]
# The pairs of the axes (1, 2: chord and normal vectors of the start; 4, 5: of the end) whose cross products the volume
# needs, and the triples of axes alone
_PAIRS = [(1, 2), (1, 4), (1, 5), (2, 4), (2, 5), (4, 5)]
_AXES_ONLY = [(1, 2, 4), (1, 2, 5), (1, 4, 5), (2, 4, 5)]


def _section_moments(a: onp.ndarray, b: onp.ndarray, w: onp.ndarray) -> onp.ndarray:
    """
    For a section between the curves of two airfoils, at the nodes of a quadrature along them (a and b, (4, node): x, z and
    their derivatives, as `Wing._outline_samples()` gives them, with the weights `w`), numbers: factors of the frames' vectors in
    its volume (times 3) by `_loft_volumes()`, as those of the determinants of `_SOLID_TRIPLES` (`_section_vectors()`).
    Each point of the section is a sum of its 6 vectors (the origin, chord and normal vectors of both ends) times 1, x
    and z, so each determinant of its side (see `_loft_volumes()`) is a sum of the vectors' determinants, with factors of
    the curves alone.
    The volume does not change when the section moves: so the terms with an origin are the change of the origin, dotted
    with a sum of cross products of the axes (factors of `_PAIRS`, including the end's flat outline); then those of
    the axes alone (`_AXES_ONLY`).
    """

    def compute():
        one, zero = onp.ones(a.shape[1]), onp.zeros(a.shape[1])
        start = onp.stack([one, a[0], a[1], zero, zero, zero])  # (vector, node)
        end = onp.stack([zero, zero, zero, one, b[0], b[1]])
        middle = onp.stack([zero, a[2], a[3], zero, b[2], b[3]]) / 2  # Of the derivatives along the outline
        terms = -((start * w)[:, None, :] * end[None]) @ middle.T  # det(X, X_s, X_t), see `_loft_volumes()`
        factors = {
            triple: sum(sign * terms[tuple(triple[i] for i in permutation)] for permutation, sign in _PERMUTATIONS)
            for triple in _TRIPLES
        }
        pairs: dict[tuple[int, int], Any] = dict.fromkeys(_PAIRS, 0.0)
        for triple, factor in factors.items():  # det(.., O_b, ..) as det(O_b, X, Y)
            if 3 in triple and 0 not in triple:
                x, y = (i for i in triple if i != 3)
                pairs[x, y] += factor * (-1 if triple.index(3) == 1 else 1)
        pairs[4, 5] += onp.sum(w * (b[0] * b[3] - b[1] * b[2])) / 2  # The flat end
        # As det(dO, X, Y) of the vectors (u_a, v_a, dO, u_b, v_b) of `_section_vectors()`, and det(X, Y, Z)
        (f12, f14, f15, f24, f25, f45) = (pairs[p] for p in _PAIRS)
        (f124, f125, f145, f245) = (factors[t] for t in _AXES_ONLY)
        by_triple = {(0, 1, 2): f12, (0, 2, 3): -f14, (0, 2, 4): -f15, (1, 2, 3): -f24, (1, 2, 4): -f25, (2, 3, 4): f45,
                     (0, 1, 3): f124, (0, 1, 4): f125, (0, 3, 4): f145, (1, 3, 4): f245}
        return [by_triple[t] for t in _SOLID_TRIPLES]

    key = (id(a), id(b), id(w))  # Of the cache's own arrays, which it keeps with the moments, so that the ids stay theirs
    kept = _kept(key)
    if kept is not None and kept[0] is a and kept[1] is b and kept[3] is w:
        return kept[2]
    value = onp.array(compute(), dtype=float)
    if not a.flags.writeable and not b.flags.writeable and not w.flags.writeable:  # Arrays of `_cached()`
        _keep(key, (a, b, value, w))
    return value


def _loft_volumes_by_moments(
    samples: list, weights: onp.ndarray, frames: tuple, chords, vectors: tuple | None = None
) -> np.ndarray:
    """
    `_loft_volumes()`, of the loft of the airfoils' curves (numbers, as `Wing._outline_samples()` gives them) in these
    frames, from factors of the curves (`_section_moments()`): the same numbers to rounding, in a few array steps of the
    frames whatever the numbers of points and sections.
    """
    f = onp.stack([_section_moments(a, b, weights) for a, b in zip(samples[:-1], samples[1:])])  # (section, triple)
    dets = (_section_vectors(frames, chords) if vectors is None else vectors)[2]
    return np.abs(np.sum(f * dets, axis=1)) / 3


# The 10 triples k < l < m of the 5 vectors of a section, relative to its start's origin: the start's chord and normal
# vectors, the change of the origin, and the end's chord and normal vectors
_SOLID_TRIPLES = [(k, l, m) for k in range(5) for l in range(k + 1, 5) for m in range(l + 1, 5)]
_K, _L, _M = (onp.array(t)[:, None] for t in zip(*_SOLID_TRIPLES))  # (triple, 1) each, to index the vectors
_K0, _L0, _M0 = _K[:, 0], _L[:, 0], _M[:, 0]
_TRIPLE_INDICES = onp.array(_SOLID_TRIPLES)  # (triple, 3)
_LEVI_CIVITA = onp.array(  # det(x, y, z) = x_i y_j z_k eps_ijk
    [[[dict(_PERMUTATIONS).get((i, j, k), 0) for k in range(3)] for j in range(3)] for i in range(3)], dtype=float
)
_NEXT, _AFTER = onp.array([1, 2, 0]), onp.array([2, 0, 1])  # The cyclic orders of x, y, z in a cross product
_ENDS, _SCALED = onp.array([0, 0, 0, 1, 1]), onp.array([True, True, False, True, True])  # Of each vector: its chord


def _section_vectors(frames: tuple, chords) -> tuple:
    """
    The 5 vectors e of each section of a straight loft in these frames (`_skin_frames()`): the chord and normal vectors
    of its start (its chord times the axes xg, zg), the change of the origin, and those of its end; as scales (section,
    5), the chords (1 for the change of the origin), and axes (section, 5, xyz), whose products they are; and the
    determinants det(e_k, e_l, e_m) of `_SOLID_TRIPLES` (section, triple), as e_k . (e_l x e_m) of the axes times their
    scales. So where only the chords are unknowns (of an `Opti`), those of the axes are numbers.
    """
    xyz_le, xg, _, zg = frames
    vectors = [xg[:-1], zg[:-1], xyz_le[1:] - xyz_le[:-1], xg[1:], zg[1:]]
    numbers = np.is_number(vectors)
    a = onp.array(vectors).transpose(1, 0, 2) if numbers else np.stack(vectors, axis=1)  # (`numpy.stack()`)
    scales = np.where(_SCALED, chords[onp.arange(np.shape(xg)[0] - 1)[:, None] + _ENDS], 1.0)
    if numbers:  # In one array operation, the same products to rounding
        t = a[:, _TRIPLE_INDICES]  # (section, triple, vector, xyz)
        dets = onp.einsum("sti,stj,stk,ijk->st", t[:, :, 0], t[:, :, 1], t[:, :, 2], _LEVI_CIVITA)
    else:
        dets = np.sum(a[:, _K0] * (a[:, _L, _NEXT] * a[:, _M, _AFTER] - a[:, _L, _AFTER] * a[:, _M, _NEXT]), axis=-1)
    return scales, a, dets * (scales[:, _K0] * scales[:, _L0] * scales[:, _M0])


def _solid_moments(
    a: onp.ndarray, b: onp.ndarray, w: onp.ndarray
) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray, onp.ndarray]:
    """
    For a section between the curves of two airfoils (a and b, (4, node), with the weights `w`, as in
    `_section_moments()`), numbers: the factors of the integrals of 1, X_j and X_j X_k over its ruled solid in the
    determinants of its 5 vectors e (`_SOLID_TRIPLES`), as arrays (10,), (5, 10) and (5, 5, 10), the factors of det_t,
    e_a[j] det_t and e_a[j] e_b[k] det_t. A point of the solid, relative to the start's origin, is X = sum_k c_k e_k, with
    c = (x_a, z_a, 0, 0, 0) on the start's curve, (0, 0, 1, x_b, z_b) on the end's, and linear along the rulings between
    them. By the divergence theorem, the integral of a homogeneous polynomial f of degree d over the solid is that of f
    det(X, X_t, X_s) / (3 + d) over its surface (as in `_mass_properties_of_loft()`): over the side, and the end's flat
    face, taken as rulings from the end's curve to a point of it. The start's face adds nothing, as it lies in a plane
    through the origin. Each integrand is a polynomial of at most degree 4 along the rulings, exact by 3 Gauss points,
    and a sum of products of c times det(e_k, e_l, e_m). Last, for the scale of rounding: the sum over the nodes of the
    absolute values of their factors of det_t in the volume, (10,). Kept for the arrays of `_cached()`.
    """
    from aerosandbox.geometry._loft import EDGE_NODES, EDGE_WEIGHTS

    def sides(start, start_slopes, end, end_slopes) -> list:
        """The sums of w c_k X_t_l X_s_m (times 1, c_a, c_a c_b) over rulings from `start` to `end` (node, 5)."""
        t = EDGE_NODES[None, :, None]  # Along the rulings
        c = (1 - t) * start[:, None] + t * end[:, None]
        c_t = end[:, None] - start[:, None] + 0 * t
        c_s = (1 - t) * start_slopes[:, None] + t * end_slopes[:, None]
        c, c_t, c_s = (x.reshape(-1, 5) for x in (c, c_t, c_s))
        weights = (w[:, None] * EDGE_WEIGHTS[None, :]).ravel()
        g = (weights[:, None, None, None] * c[:, :, None, None] * c_t[:, None, :, None] * c_s[:, None, None, :]).reshape(-1, 125)
        per_node = triples(g.reshape(len(start), -1, 125).sum(axis=1))  # (node, triple)
        return [g.sum(axis=0), c.T @ g, (c[:, :, None] * c[:, None, :]).reshape(-1, 25).T @ g, onp.abs(per_node).sum(axis=0)]

    def triples(total: onp.ndarray) -> onp.ndarray:
        """The factors (..., 125) of det(e_k, e_l, e_m) as those of the triples k < l < m, (..., 10)."""
        total = total.reshape(-1, 5, 5, 5)
        return onp.stack([
            sum(sign * total[(slice(None), *(triple[i] for i in permutation))] for permutation, sign in _PERMUTATIONS)
            for triple in _SOLID_TRIPLES
        ], axis=-1)

    def compute():
        n = a.shape[1]
        start, end, start_slopes, end_slopes = (onp.zeros((n, 5)) for _ in range(4))
        start[:, :2], end[:, 2], end[:, 3:] = a[:2].T, 1.0, b[:2].T
        start_slopes[:, :2], end_slopes[:, 3:] = a[2:].T, b[2:].T
        sums = [
            x + y for x, y in zip(
                sides(start, start_slopes, end, end_slopes),
                sides(end, end_slopes, onp.tile(end[:1], (n, 1)), 0 * end_slopes),
            )
        ]
        factors = [
            (triples(total) / (3 + degree)).reshape((5,) * degree + (len(_SOLID_TRIPLES),))
            for total, degree in zip(sums[:3], (0, 1, 2))
        ]
        return (*factors, sums[3] / 3)

    key = ("solid", id(a), id(b), id(w))  # Of the cache's own arrays, which it keeps with the moments
    kept = _kept(key)
    if kept is not None and kept[0] is a and kept[1] is b and kept[3] is w:
        return kept[2]
    value = compute()
    if not a.flags.writeable and not b.flags.writeable and not w.flags.writeable:
        _keep(key, (a, b, value, w))
    return value


def _loft_integrals_by_moments(
    samples: list, weights: onp.ndarray, frames: tuple, chords, origin
) -> tuple[list, Any]:
    """
    The integrals of 1, x, y, z, x^2, y^2, z^2, xy, yz, xz over the loft of the airfoils' curves (numbers, as
    `Wing._outline_samples()` gives them) in these frames, with (x, y, z) relative to `origin`, of either sign, and the sum of
    the absolute values of its terms: `volume_moments` of `_mass_properties_of_loft()`, the same numbers to rounding,
    from factors of the curves (`_solid_moments()`), in a few array steps whatever the numbers of points and sections.
    """
    scales, axes, dets = _section_vectors(frames, chords)  # dets: (section, triple)
    e = scales[:, :, None] * axes  # (section, vector, xyz)
    f0, f1, f2, f_abs = (
        onp.stack(f) for f in zip(*(_solid_moments(a, b, weights) for a, b in zip(samples[:-1], samples[1:])))
    )
    volume = np.sum(f0 * dets, axis=-1)  # (section,)
    g1 = np.sum(f1 * dets[:, None, :], axis=-1)  # (section, 5)
    g2 = np.sum(f2 * dets[:, None, None, :], axis=-1)  # (section, 5, 5)
    first = np.sum(g1[:, :, None] * e, axis=1)  # (section, xyz), relative to each section's start
    second = np.sum(np.sum(g2[:, :, :, None, None] * e[:, :, None, :, None] * e[:, None, :, None, :], axis=1), axis=1)
    shift = frames[0][:-1] - origin
    sums = np.sum(np.concatenate([  # (section, 13): the volume, the first moments, the second ones (j, k)
        volume[:, None], first + shift * volume[:, None],
        np.reshape(second + shift[:, :, None] * first[:, None, :] + first[:, :, None] * shift[:, None, :]
                   + shift[:, :, None] * shift[:, None, :] * volume[:, None, None], (-1, 9)),
    ], axis=1), axis=0)
    integrals = [sums[i] for i in (0, 1, 2, 3, 4, 8, 12, 5, 9, 6)]  # 1, x, y, z, xx, yy, zz, xy, yz, xz
    # The scale of rounding: of the terms that cancel, also where the volume is zero, as for a flat plate
    return integrals, np.sum(f_abs * np.abs(dets))


def _blended_moments(outlines: list, w: onp.ndarray) -> tuple[list, list]:
    """
    For the curves of K airfoils (numbers, (4, node) each at the same nodes, with the weights `w`, as
    `Wing._outline_samples()` gives them), blended as the sum of f_k times curve k, with shares f that sum to 1: the
    moments of `_loft.outline_moments()` of the blend, each a
    homogeneous polynomial of degree p + q + 2 in f, as (its value for K = 1, [(monomials, factors)] of each moment),
    a monomial being a sorted tuple of the indices k. Kept for the arrays of `_cached()`.
    """
    import itertools

    from aerosandbox.geometry._loft import POWERS

    key = ("blend", id(w)) + tuple(id(o) for o in outlines)
    kept = _kept(key)
    if kept is not None and all(a is b for a, b in zip(kept[0], outlines)) and kept[2] is w:
        return kept[1]
    k = len(outlines)
    c = onp.stack([onp.asarray(o, float) for o in outlines])  # (K, 4, node)
    xs, zs, ds = c[:, 0], c[:, 1], c[:, 3]
    edge_weights = w
    polynomials = []
    for p, q in POWERS:
        products = (edge_weights / (p + 1))[:, None]  # (edge point, the products of the indices so far)
        for factor in [xs] * (p + 1) + [zs] * q + [ds]:
            products = (products[:, :, None] * factor.T[:, None, :]).reshape(len(edge_weights), -1)
        terms: dict[tuple, float] = {}
        for indices, value in zip(itertools.product(range(k), repeat=p + q + 2), products.sum(axis=0)):
            monomial = tuple(sorted(indices))
            terms[monomial] = terms.get(monomial, 0.0) + value
        polynomials.append((list(terms), onp.array(list(terms.values()))))
    value = ([float(f[0]) for _, f in polynomials] if k == 1 else [], polynomials)
    if all(not onp.asarray(o).flags.writeable for o in outlines) and not w.flags.writeable:  # Arrays of `_cached()`
        _keep(key, (outlines, value, w))
    return value


def _cannot_fold(has_span, xyz_le, xg, zg, directions, chords, coordinates, dets=None) -> onp.ndarray:
    """
    Which sections cannot fold (see `_fold_margins()`), by a test that is sufficient, and cheap: along a section, the
    cross-section's normal n(t) = A(t) x B(t), of the blended chord and normal vectors, is quadratic in t, so the line
    of a point across that plane, n(t) . D, is (1 - t)^2 n_a . D + t (1 - t) (U_a x V_b + U_b x V_a) . D + t^2 n_b . D,
    with D = dO + x' U_b + z' V_b - x U_a - z V_a. Where these three Bernstein coefficients are positive for every
    point, so is n(t) . D for every t in [0, 1], and the margin too. Each coefficient is linear in the point's
    coordinates, so its smallest value over the box of the airfoils' points is a lower bound of its smallest over the
    points. (A step cannot fold; a zero chord makes a coefficient zero, which leaves the section to the margins.) The
    coefficients' factors are determinants of the section's 5 vectors (U_a, V_a, dO, U_b, V_b), those of
    `_section_vectors()` (`dets`, if the caller has them), signed along the section as n(1/2) . direction.
    """
    if dets is None:
        dets = _section_vectors((xyz_le, xg, None, zg), chords)[2]
    u, v = chords[:, None] * xg, chords[:, None] * zg
    # n(1/2) is a quarter of (U_a + U_b) x (V_a + V_b)
    sign = onp.sign(onp.einsum("si,sj,sk,ijk->s", u[:-1] + u[1:], v[:-1] + v[1:], directions, _LEVI_CIVITA))
    factors = ((sign[:, None] * dets) @ _FOLD_FACTORS).reshape(-1, 3, 5)  # (section, coefficient, 1 x' z' x z)
    if all(c is coordinates[0] for c in coordinates):  # One airfoil: one box
        box = _box(coordinates[0])
        low, high = onp.array(box[:2] * 2), onp.array(box[2:] * 2)
    else:
        boxes = onp.array([_box(c) for c in coordinates])  # (xsec, 4)
        low = onp.concatenate([boxes[1:, :2], boxes[:-1, :2]], axis=-1)[:, None]
        high = onp.concatenate([boxes[1:, 2:], boxes[:-1, 2:]], axis=-1)[:, None]
    linear = factors[..., 1:]
    lowest = factors[..., 0] + onp.add.reduce(onp.minimum(linear * low, linear * high), axis=-1)
    return ~has_span | (lowest > 0).all(axis=1)


# The factors of the determinants det(e_k, e_l, e_m) of `_SOLID_TRIPLES` (rows), of e = (U_a, V_a, dO, U_b, V_b), in the
# three Bernstein coefficients of `_cannot_fold()` (columns: coefficient, then the factor of 1, x', z', x and z)
_FOLD_TERMS = {  # (triple, coefficient, term): factor
    ((0, 1, 2), 0, 0): 1, ((0, 1, 3), 0, 1): 1, ((0, 1, 4), 0, 2): 1,  # (U_a x V_a) . D
    ((0, 2, 4), 1, 0): -1, ((1, 2, 3), 1, 0): 1, ((0, 3, 4), 1, 1): -1, ((1, 3, 4), 1, 2): -1,  # (U_a x V_b + U_b x V_a) . D
    ((0, 1, 3), 1, 3): 1, ((0, 1, 4), 1, 4): 1,
    ((2, 3, 4), 2, 0): 1, ((0, 3, 4), 2, 3): -1, ((1, 3, 4), 2, 4): -1,  # (U_b x V_b) . D
}
_FOLD_FACTORS = onp.array(
    [[_FOLD_TERMS.get((triple, c, k), 0) for c in range(3) for k in range(5)] for triple in _SOLID_TRIPLES], dtype=float
)


def _numbers_cross(a: onp.ndarray, b: onp.ndarray) -> onp.ndarray:
    """`numpy.cross()` of arrays (..., 3) of numbers, without its overhead."""
    return a[..., _NEXT] * b[..., _AFTER] - a[..., _AFTER] * b[..., _NEXT]


def _box(points: onp.ndarray) -> tuple:
    """The smallest and largest x and z of an airfoil's points (x low, z low, x high, z high), kept for those of
    `_cached()`."""
    key = ("box", id(points))
    kept = _kept(key)
    if kept is not None and kept[0] is points:
        return kept[1]
    box = (*onp.min(points, axis=0), *onp.max(points, axis=0))
    if not points.flags.writeable:
        _keep(key, (points, box))
    return box


_FOLD_T = onp.linspace(0, 1, 5)[:, None, None]  # Where along a section `_fold_margins()` looks


def _fold_margins(has_span, xyz_le, xg, zg, directions, chords, coordinates) -> onp.ndarray:
    """
    How much of each section of a straight loft is left on the inside of its kinks, from NumPy arrays (see
    `Wing._check_folds()`; the frames, and `coordinates`, a list of the airfoils' points (point, 2) that correspond):
    the smallest, over the points and along the section, of the length of the line from a point to the same one of
    the next cross-section across the plane there (spanned by the chord and normal vectors, blended), as a fraction of
    the section's length: 1 for parallel planes, 0 or less where it folds. NaN for steps. (At a cross-section of zero
    chord, the plane has no normal: there, the other values of t count.) That length is linear in the points'
    coordinates: the smallest one is that of a product of them with factors of the frames.
    """
    t = _FOLD_T
    u, v = chords[:, None] * xg, chords[:, None] * zg
    normals = _numbers_cross((1 - t) * u[:-1] + t * u[1:], (1 - t) * v[:-1] + t * v[1:])  # (t, section, xyz)
    normals *= onp.sign(onp.sum(normals[2] * directions, axis=-1))[:, None]  # Along the section
    lengths = onp.linalg.norm(normals, axis=-1) * onp.sum((xyz_le[1:] - xyz_le[:-1]) * directions, axis=-1)
    ### Of the line from a point (x, z) of cross-section a to (x', z') of b: dO + x' U_b + z' V_b - x U_a - z V_a
    along = onp.einsum("tsi,ksi->stk", normals, onp.stack([u[1:], v[1:], -u[:-1], -v[:-1]]))  # (section, t, 4)
    start = onp.einsum("tsi,si->st", normals, xyz_le[1:] - xyz_le[:-1])
    if all(c is coordinates[0] for c in coordinates):  # One airfoil: x' = x, z' = z
        across = onp.min((along[..., :2] + along[..., 2:]) @ coordinates[0].T, axis=-1)
    else:
        points = onp.concatenate([onp.stack(coordinates[1:]), onp.stack(coordinates[:-1])], axis=-1)  # (s, point, 4)
        across = onp.min(along @ points.transpose(0, 2, 1), axis=-1)
    with onp.errstate(all="ignore"):
        ratios = onp.where(lengths.T > 0, (start + across) / lengths.T, onp.inf)
    return onp.where(has_span, onp.min(ratios, axis=1), onp.nan)


# Constants of `Wing._frames_of_numbers()`, as the general path makes them
_X_AXIS, _CROSS_X = onp.array([[1, 0, 0]]), onp.array([[0, 0, 0], [0, 0, 1], [0, -1, 0]])
_YZ, _Y_AXIS = onp.array([0, 1, 1]), onp.array([[0, 1, 0]])
_XZ, _NORMAL = onp.array([1.0, 0.0, 1.0]), onp.array([[0.0, 1.0, 0.0]])
_MIRROR = onp.array([1.0, -1.0, 1.0])
_CHECKING_PIECES = contextvars.ContextVar("checking pieces", default=False)  # Of `Wing._warn_of_cut_planes()`
_NO_PLANE = onp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # Of `Wing._with_carried_planes()`: the frame's own


def _lies_on_plane_of_symmetry(xyz_le, chords):
    """
    Whether each of these leading edges (cross-section, xyz) of a symmetric wing lies on its plane of symmetry: its y
    within 0.1% of the largest of these chords of it, as rounding in a file leaves it. There `_root_cut()` cuts a root
    onto the plane, so that the halves meet; `_root_is_last()` and `_frames_of_numbers()` decide by the same, and
    `_get_bodies()` by `_plane_of_symmetry_tolerance()` (so that arrays without values, whose NaN fails both tests, are
    cut). In the library of the inputs.
    """
    return np.abs(xyz_le[:, 1]) < _plane_of_symmetry_tolerance(chords)


def _plane_of_symmetry_tolerance(chords):
    """How far from the plane of symmetry a leading edge still lies on it (`_lies_on_plane_of_symmetry()`): 0.1% of the
    largest chord."""
    return 1e-3 * np.max(chords)


def _twist_axes_of_numbers(yg: onp.ndarray, twist: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray]:
    """`_twist_axes()` of NumPy arrays, without `x_axis`: the same operations, in NumPy alone."""
    radians = onp.radians(twist)
    sin, cos = onp.sin(radians)[:, None], onp.cos(radians)[:, None]
    normal = yg @ _CROSS_X
    return cos * _X_AXIS - sin * normal, cos * normal + sin * _X_AXIS


def _twist_axes(
    yg: np.ndarray, twist: np.ndarray, x_axis: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the x- and z-axes of frames that are twisted about their y-axes, which are normal to the x-axis of the airplane
    (or to `x_axis`, the untwisted chord of a wing that a frame turned).

    Parameters
    ----------
    yg : np.ndarray
        The y-axes: unit vectors in geometry axes, with a row for each frame.
    twist : np.ndarray
        The twist angle of each frame [degrees].
    """
    sin, cos = np.sind(twist)[:, None], np.cosd(twist)[:, None]
    if x_axis is not None:
        x = x_axis[None, :]
        normal = np.cross(x, yg)
        return cos * x - sin * normal, cos * normal + sin * x
    x = np.array([[1, 0, 0]])
    normal = yg @ np.array([[0, 0, 0], [0, 0, 1], [0, -1, 0]])  # np.cross(x, yg)
    return cos * x - sin * normal, cos * normal + sin * x


def _get_airfoil_of_loft(
    xsec_a: "WingXSec", xsec_b: "WingXSec", span_fraction: float, same_points: bool | None = None
) -> Airfoil:
    """
    Return the airfoil of the surface between two cross-sections, at a fraction of the span between them.

    The surface is ruled: its points vary linearly along the span. Airfoils are these points divided by the chord,
    so each of the two counts in proportion to its chord. `same_points`: `_have_the_same_points()` of the two, where the
    caller knows that they differ (as `subdivide_sections()`, once for each section, not for each piece: comparing
    airfoils takes most of its time).
    """
    airfoil_a, airfoil_b = xsec_a.airfoil, xsec_b.airfoil
    if same_points is None and _are_known_to_be_equal(airfoil_a, airfoil_b):
        return airfoil_a
    if same_points is None:
        same_points = _have_the_same_points([airfoil_a, airfoil_b])

    weight_a = (1 - span_fraction) * xsec_a.chord
    weight_b = span_fraction * xsec_b.chord
    fraction = share(weight_b, weight_a + weight_b, span_fraction)  # (Two chords of zero: as if equal)
    return _blend_of_loft(airfoil_a, airfoil_b, fraction, same_points)


class _Tangent:
    """
    A tangent of a smooth wing's airfoils at one end of a curved section (see `_curve_shapes()`): its chart, and for
    Kulfan airfoils its parameters, as a `KulfanAirfoil` (of [m] times the knot length, not an airfoil of its own), whose
    chart is their formula with x = m sin^2(a / 2), m the chords' tangent.
    """

    def __init__(self, chart, kulfan: KulfanAirfoil | None = None):
        self.chart, self.kulfan = chart, kulfan


def _kulfan_tangents(airfoils: list, chords: list, h2, curved, i: int, name: str) -> list[KulfanAirfoil]:
    """
    The tangents of Kulfan airfoils of the same exponents and numbers of weights (cross-section j's is `airfoils[j]`)
    at both ends of the curved section i, as `_chart.tangent_charts()` has those of other airfoils, but of their
    parameters: of the camber (wu + wl) / 2 and half thickness (wu - wl) / 2 of each pair of weights, of the leading
    edge's weight (a camber) and of the trailing edge's thickness, each times the chord. So the blend is a Kulfan
    airfoil again, for geometry and the analyses alike (Peter, 2027-01-02; its thickness at an x/c can dip below both
    airfoils' where they differ much, 1.6% at x/c 0.42 between e423 and naca0012, of equal thickness there).
    """
    from aerosandbox.geometry._loft import limited_tangents

    def tangents(get):
        return [value for value, _ in limited_tangents(h2, curved, i, lambda j: chords[j] * get(airfoils[j]))]

    camber = tangents(lambda a: (a.upper_weights + a.lower_weights) / 2)
    half = tangents(lambda a: (a.upper_weights - a.lower_weights) / 2)
    edge, thickness = tangents(lambda a: a.leading_edge_weight), tangents(lambda a: a.TE_thickness)
    return [
        KulfanAirfoil(
            name=f"{name}, tangent at {i + end}", upper_weights=camber[end] + half[end],
            lower_weights=camber[end] - half[end], leading_edge_weight=edge[end], TE_thickness=thickness[end],
            N1=airfoils[i].N1, N2=airfoils[i].N2,
        )
        for end in (0, 1)
    ]


def _curve_shapes(xsecs: list["WingXSec"], h2, curved, i: int, charts: list | None = None) -> tuple[list, list, list]:
    """
    The 4 shapes of the cross-sections of the curved section i of a smooth wing, and their factors: (shapes, omegas,
    sigmas). At the fraction u of the section, the cross-section's airfoil is sum(f_k shape_k), with f_k = h_k(u)
    omega_k / S, S = sum(h_k(u) omega_k sigma_k) and h the Hermite basis functions h00, h10, h01, h11: the cubic Hermite
    curve of the airfoils' numbers times their chords, with the limited tangents of `_loft.limited_tangents()`,
    divided by that of the chords. A shape is an index j (the airfoil of cross-section j) or a `_Tangent`: [the
    airfoil of i, the tangent at i, the airfoil of i + 1, the tangent at i + 1], with omega [c_i, 1, c_(i + 1), 1] and
    sigma [1, m_i, 1, m_(i + 1)], m the tangents of the chords. Where the airfoils around (those of i - 1 to i + 2)
    are equal, the tangents are those of the airfoil, times the chords' tangents: [i, i, i + 1, i + 1], omega [c_i,
    m_i, c_(i + 1), m_(i + 1)], sigma 1 (so sum(f_k) = 1, and the airfoil is theirs). `charts`: of the cross-sections'
    airfoils (`Wing._charts()`), if the caller has them.
    """
    from aerosandbox.geometry._loft import limited_tangents

    chords = [xsec.chord for xsec in xsecs]
    (m0, _), (m1, _) = limited_tangents(h2, curved, i, lambda j: chords[j])
    around = range(max(i - 1, 0), min(i + 3, len(xsecs)))
    airfoils = [xsec.airfoil for xsec in xsecs]
    first = airfoils[around[0]]

    def equal(a, b) -> bool:
        if a is b:
            return True
        keys = [_airfoil_key(x) for x in (a, b)]  # (The same points, or parameters, whatever their names)
        if None in keys:  # As copies of tensors that a tree gives each cross-section
            return _have_the_same_points([a, b])
        return keys[0] == keys[1]

    if all(equal(first, airfoils[j]) for j in around):
        return [i, i, i + 1, i + 1], [chords[i], m0, chords[i + 1], m1], [1.0, 1.0, 1.0, 1.0]
    name = airfoils[i].name if airfoils[i].name == airfoils[i + 1].name else f"{airfoils[i].name} to {airfoils[i + 1].name}"
    near = [airfoils[j] for j in around]
    from aerosandbox.geometry._chart import chart_of, tangent_charts

    if all(isinstance(a, KulfanAirfoil) for a in near) and all(
        np.is_number(x) and x == y
        for a in near
        for x, y in ((a.N1, near[0].N1), (a.N2, near[0].N2), (np.length(a.upper_weights), np.length(near[0].upper_weights)),
                     (np.length(a.lower_weights), np.length(near[0].lower_weights)))
    ):  # The tangents of their parameters: each cross-section is a Kulfan airfoil, its chart the formula
        from aerosandbox.geometry._chart import _KulfanChart

        kulfans = _kulfan_tangents(airfoils, chords, h2, curved, i, name)
        tangents = [_Tangent(_KulfanChart(k, chord=m), k) for k, m in zip(kulfans, (m0, m1))]
    else:
        charts = [chart_of(a) for a in airfoils] if charts is None else charts
        tangents = [_Tangent(c) for c in tangent_charts(charts, chords, h2, curved, i, name)]
    return [i, tangents[0], i + 1, tangents[1]], [chords[i], 1.0, chords[i + 1], 1.0], [1.0, m0, 1.0, m1]


def _curve_shares(omegas: list, sigmas: list, u) -> list:
    """The shares f_k of `_curve_shapes()` at the fractions `u` (numbers, or arrays of any library)."""
    from aerosandbox.geometry._loft import hermite_bases

    bases = hermite_bases(u)
    g = [b * w for b, w in zip(bases, omegas)]
    total = sum(x * s for x, s in zip(g, sigmas))
    limits = [bases[0], 0 * u, bases[2], 0 * u]  # (Chords of zero: as if equal)
    return [share(x, total, limit) for x, limit in zip(g, limits)]


def _get_airfoil_of_curve(
    xsecs: list["WingXSec"], shapes: tuple, u, loft_curve: tuple, wing_name: str = ""
) -> Airfoil:
    """
    The airfoil at the fraction `u` of a curved section of a smooth wing, of its `_curve_shapes()`: that of both
    cross-sections where the airfoils around are equal; of Kulfan airfoils, the Kulfan airfoil of the sum of their
    parameters and the tangents of those (`_kulfan_tangents()`), for geometry and the analyses alike; else one whose
    chart (`_sum_chart`) is the sum of the 4 shapes' charts with their shares (`_chart._SumChart`), which all of
    geometry reads: an `_AirfoilOfCurve`, at the union of the two airfoils' points, or for shares that are unknowns of
    an `Opti`, a `_KulfanOfCurve`, with the Kulfan parameters of fits of the airfoils of coordinates.
    """
    items, omegas, sigmas = shapes
    i = items[0]
    a, b = xsecs[i].airfoil, xsecs[i + 1].airfoil
    f = _curve_shares(omegas, sigmas, u)
    if not isinstance(items[1], _Tangent):  # The airfoils around are equal
        if a is b or isinstance(a, KulfanAirfoil) or _are_known_to_be_equal(a, b):
            return a
        ### Of the same points (by another name, or copies of tensors): point by point, exactly those, with
        ### derivatives by both
        fraction = f[2] + f[3]
        assert a.coordinates is not None and b.coordinates is not None
        name = a.name if a.name == b.name else _blend_name(a.name, b.name, fraction)
        return _AirfoilOfLoft(name, a.coordinates + fraction * (b.coordinates - a.coordinates), a, b, fraction)
    name = a.name if a.name == b.name else _blend_name(a.name, b.name, f[2])
    if items[1].kulfan is not None:  # Of Kulfan airfoils: the Kulfan airfoil of the sum of the parameters
        kulfans = [a, items[1].kulfan, b, items[3].kulfan]
        return KulfanAirfoil(
            name=name,
            **{key: sum(s * getattr(k, key) for s, k in zip(f, kulfans)) for key in a.kulfan_parameters},
            N1=a.N1,
            N2=a.N2,
        )
    from aerosandbox.geometry._chart import _SumChart, chart_of, has_nose, outline, union_knots

    charts = [chart_of(a), items[1].chart, chart_of(b), items[3].chart]
    chart = _SumChart(charts, f, name)
    kulfans = None
    if np.library_of(f) == "unsolved":  # Coordinates can't be variables
        fits: list = [None] * len(xsecs)
        for j in range(max(i - 1, 0), min(i + 3, len(xsecs))):
            airfoil = xsecs[j].airfoil
            if not isinstance(airfoil, KulfanAirfoil) and not np.is_number(airfoil.coordinates):
                raise ValueError(
                    f"The smooth wing '{wing_name}' joins the airfoil '{airfoil.name}', whose coordinates are unknowns of an "
                    "`Opti`, to a different airfoil where the chords or positions are unknowns too: its cross-sections "
                    "there are Kulfan airfoils fitted to the two, which needs their coordinates as numbers. Give its "
                    "shape as a `KulfanAirfoil` whose weights are the unknowns, or use `loft=\"straight\"`."
                )
            fits[j] = airfoil if isinstance(airfoil, KulfanAirfoil) else airfoil._normalize_to_kulfan_airfoil()["airfoil"]
        tangents = _kulfan_tangents(fits, [x.chord for x in xsecs], *loft_curve, i, name)
        kulfans = [fits[i], tangents[0], fits[i + 1], tangents[1]]
    if kulfans is not None:
        blend = _KulfanOfCurve(
            name=name,
            **{key: sum(s * getattr(k, key) for s, k in zip(f, kulfans)) for key in kulfans[0].kulfan_parameters},
            N1=kulfans[0].N1,
            N2=kulfans[0].N2,
        )
        blend._sum_chart = chart
        return blend
    own = [charts[0], charts[2]]  # Its points: at the union of those of its two airfoils (the chart is exact between)
    points = outline(chart, union_knots(own, 0), union_knots(own, 1), has_nose(charts))
    return _AirfoilOfCurve(name, points, chart)


class _AirfoilOfCurve(Airfoil):
    """
    The airfoil of a cross-section of a smooth wing's curve between two different airfoils (see `_curve_shapes()`),
    of coordinates: its chart (`_sum_chart`) is the sum of the 4 shapes' charts, and its points are at the union of
    theirs.
    """

    _private_data = ("_sum_chart",)

    def __init__(self, name, coordinates, chart):
        super().__init__(name=name, coordinates=coordinates)
        self._sum_chart = chart


class _KulfanOfCurve(KulfanAirfoil):
    """
    The airfoil of `_get_airfoil_of_curve()` of airfoils of coordinates, by shares that are unknowns of an `Opti`: for
    the analyses, the Kulfan airfoil of the sum of the Kulfan parameters of their fits and of the tangents of those
    (`_kulfan_tangents()`); its chart (`_sum_chart`), which all of geometry reads, is the sum of the airfoils' charts and
    of the tangents at each x/c (`_chart.tangent_charts()`).
    """

    _private_data = ("_sum_chart",)
    _sum_chart = None


def _have_the_same_points(airfoils: list[Airfoil]) -> bool:
    """
    Whether airfoils of coordinates (not Kulfan airfoils, which blend their weights) have equal points, whatever their
    names, in every library: such as copies of tensors that a tree gives each cross-section, where a NumPy airfoil was
    one object. Numbers by their values; others decided on their values and held (`np._dispatch.hold()`). Where JAX or PyTorch
    trace them, they have none: False, so they are repaneled, as airfoils that differ, which `jax.jit()` cannot trace
    (`Airfoil.LE_index` raises).
    """
    coordinates = []
    for airfoil in airfoils:
        if isinstance(airfoil, KulfanAirfoil) or airfoil.coordinates is None:
            return False
        coordinates.append(airfoil.coordinates)
    if any(np.shape(c) != np.shape(coordinates[0]) for c in coordinates):
        return False

    def decide(*values) -> bool:
        return np.is_number(values) and all(
            bool(onp.array_equal(v, values[0])) for v in values[1:]
        )

    if np.is_number(coordinates):
        return decide(*coordinates)
    return hold(
        decide, *coordinates, message="whether the airfoils of a loft have the same points"
    )


def _blend_of_loft(
    airfoil_a: Airfoil, airfoil_b: Airfoil, fraction, same_points: bool
) -> Airfoil:
    """
    The blend of two airfoils with `fraction` of `airfoil_b`, at the same x/c of each side (see `_chart`): of Kulfan
    airfoils, the blend of their parameters, which is that; else an `_AirfoilOfLoft`, whose curve is the blend of their
    curves, with its points at the union of theirs. Airfoils with the same points blend point by point, so the blend
    has exactly their points, and derivatives by both. By a fraction of unknowns of an `Opti`, of airfoils of
    coordinates: a Kulfan airfoil for the analyses (`Airfoil.blend_with_another_airfoil()`), whose curve is still the
    blend of theirs (`_chart.chart_of()`).
    """
    name = airfoil_a.name if airfoil_a.name == airfoil_b.name else _blend_name(airfoil_a.name, airfoil_b.name, fraction)
    if same_points:
        a, b = airfoil_a.coordinates, airfoil_b.coordinates
        assert a is not None and b is not None
        return _AirfoilOfLoft(name, a + fraction * (b - a), airfoil_a, airfoil_b, fraction)
    kulfans = isinstance(airfoil_a, KulfanAirfoil) and isinstance(airfoil_b, KulfanAirfoil)
    if kulfans:
        return airfoil_a.blend_with_another_airfoil(airfoil=airfoil_b, blend_fraction=fraction)
    if np.library_of(fraction) == "unsolved":  # In the airfoils' own axes, as the curve, also where `airfoil_a` is a KulfanAirfoil
        return Airfoil.blend_with_another_airfoil(airfoil_a, airfoil=airfoil_b, blend_fraction=fraction)
    from aerosandbox.geometry._chart import chart_of, has_nose, outline, union_knots, _BlendChart

    charts = [chart_of(airfoil_a), chart_of(airfoil_b)]
    blend = _BlendChart(*charts, fraction, name)
    points = outline(blend, union_knots(charts, 0), union_knots(charts, 1), has_nose(charts))
    return _AirfoilOfLoft(name, points, airfoil_a, airfoil_b, fraction)


class _AirfoilOfLoft(Airfoil):
    """
    A blend of the coordinates of two airfoils, whose camber and thickness are the same blend of theirs.

    That is so for the blend by an optimization variable, too (see `KulfanAirfoil.blend_with_another_airfoil()`), so
    analyses that use the camber, such as `VortexLatticeMethod`, give the same results with numbers and variables.
    """

    _private_data = ("_airfoils", "_blend_fraction")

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


class _DeflectedAirfoil(Airfoil):
    """
    An airfoil with deflected control surfaces, of `Wing._with_deflected_shape()`, for drawings and exports: its points
    are those of `Airfoil.add_control_surface()`, and its curve is that of the undeflected airfoil, turned the same way
    (see `_chart._DeflectedChart`), so that it joins the next airfoil at the same x/c of the undeflected ones, also
    where a side of the deflected one turns back in x.
    """

    _private_data = ("_undeflected", "_deflections", "_scale")

    def __init__(self, coordinates, undeflected: Airfoil, deflections: list, scale):
        super().__init__(name=undeflected.name, coordinates=coordinates)
        self._undeflected, self._deflections, self._scale = undeflected, deflections, scale


class WingXSec(AeroSandboxObject):
    """
    A cross-section ("X-section") of a wing: its position, chord, twist, airfoil and control surfaces.
    """

    # Of a cross-section that `Wing.subdivide_sections()` cut beside a kink or at a root that the plane of symmetry cuts:
    # the plane of the whole's skin there, as its leading edge's move and its xg and zg for the skin, each in the terms of
    # the axes xg, yg, zg of its own frame (row, axis: `Wing._with_carried_planes()`); None for all others. So it moves
    # with an edit of the cross-section, and goes with it into a copy, another wing, a file.
    _skin_plane = None
    _private_data = ("_skin_plane",)

    def __init__(
        self,
        xyz_le: ArrayLike | None = None,
        chord: Scalar = 1.0,
        *,
        twist_deg: Scalar = 0.0,
        airfoil: Airfoil | None = None,
        control_surfaces: list["ControlSurface"] | None = None,
        analysis_specific_options: dict[type | str, dict[str, Any]] | None = None,
        crease: bool = False,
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
            Twist angle about the leading edge, positive nose-up [degrees], whatever the order of the cross-sections.

            The twist axis is the direction of the span there, in the Y-Z plane (halfway between the sections on
            both sides), pointing toward +y: the way that the wing as a whole runs from its first cross-section to
            its last, or the opposite way if that is toward -y (or, for a wing with no extent in y, such as a fin,
            downward). The upper side of the airfoil and positive deflections of the control surfaces (trailing edge
            down) follow the same axes. So a left wing, given from root to tip, is the left half of a symmetric
            wing, and a fin is the same drawn upward or downward. (In 4.x, the axis ran from each section to the
            next, so a wing that ran toward -y was upside down.) A wing that a frame turns keeps the axes that it
            has in its own axes, and so does a deformed wing. At the root of a symmetric wing, the axis is the span
            of the first section, as in AVL, not the y-axis; where the skin is cut there by the plane of symmetry
            (see `Wing`), its chord line in that plane has an incidence of atan(tan(twist) / cos(dihedral)) in side
            view, the twist that `export_XFLR5_xml()` writes for XFLR5, which twists the root about the y-axis.
        airfoil : Airfoil | None
            Airfoil associated with this cross-section. [aerosandbox.Airfoil]
        control_surfaces : list["ControlSurface"] | None
            A list of control surfaces in the form of ControlSurface objects.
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
            >>>     asb.AVL: dict(
            >>>         cl_alpha_factor=1.0,
            >>>     )
            >>> }
        crease : bool
            Whether the surface of a smooth loft (`Wing(loft="smooth")`) has a crease here: the intervals next to
            this cross-section are straight, and the curves beyond meet them tangentially. In a straight loft, every
            cross-section is a crease.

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
                stacklevel=_user_stacklevel(),
            )
            airfoil = Airfoil("naca0012")
        if control_surfaces is None:
            control_surfaces = []
        _check_kind(control_surfaces, "control_surfaces=", ControlSurface)
        if analysis_specific_options is None:
            analysis_specific_options = {}

        self.xyz_le = np.array(xyz_le)
        self.chord = chord
        self.twist_deg = twist_deg
        self.airfoil = airfoil
        self.control_surfaces = control_surfaces
        self.analysis_specific_options = analysis_specific_options
        self.crease = crease

        ### Handle deprecated arguments
        if (
            "control_surface_is_symmetric" in deprecated_kwargs
            or "control_surface_hinge_point" in deprecated_kwargs
            or "control_surface_deflection" in deprecated_kwargs
        ):
            import warnings

            warnings.warn(
                "The arguments `control_surface_is_symmetric`, `control_surface_hinge_point` and "
                "`control_surface_deflection` of `WingXSec` are deprecated, and work until version 6. Give "
                "`control_surfaces=[asb.ControlSurface(...)]` instead.",
                DeprecationWarning,
                stacklevel=_user_stacklevel(),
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

    crease = False  # Objects from old files don't have it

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
        new_xsec = self.copy()
        new_xsec.xyz_le = new_xsec.xyz_le + np.array(xyz)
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
        deflection_deg: Vectorizable = 0.0,
        hinge_point: Scalar = 0.75,
        trailing_edge: bool = True,
        analysis_specific_options: dict[type | str, dict[str, Any]] | None = None,
        deflection_limits_deg: tuple[Scalar, Scalar] | None = None,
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
        deflection_deg : Vectorizable
            Control deflection, in degrees. Positive moves the trailing edge down, on the upper side of the airfoil
            (see `Wing`), whatever the order of the cross-sections. On a fin, drawn upward or downward, positive moves
            the trailing edge to the right (+y), so a rudder turns the nose right (positive `Cn`): the opposite of the
            usual convention for rudders. An array is a batch of them, which broadcasts with the operating point's
            in the analyses and in `asb.Trim`.
        hinge_point : Scalar
            The location of the control surface hinge, as a fraction of chord. A float in the
            range of 0 to 1.
        trailing_edge : bool
            Is the control surface on the trailing edge? If False, control surface is on the
            leading edge. (e.g., True for flaps, False for slats.) A positive deflection turns both
            kinds in the same direction, as in AVL: the trailing edge down, or the leading edge up.
            So, a drooped leading edge has a negative deflection. Support is experimental for
            leading-edge control surfaces; be aware that not all modules may treat this
            correctly.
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
        deflection_limits_deg : tuple[Scalar, Scalar] | None
            The least and the greatest deflection that the surface can reach, in degrees, in the sign of
            `deflection_deg`, such as (-20, 25). They bound the hinge: where surfaces share one (at one `hinge_point` of
            a cross-section, such as a flap and an aileron, or the elevator and the rudder of a V-tail), their
            deflections add up on each side, as the analyses deflect them, and the sum lies within the limits of each.
            For a surface that is not symmetric, each side of the pair on its own: the mirrored side deflects by
            -`deflection_deg`, and its deflection, too, lies within them. None (the default): not known, and nothing
            checks them. Nothing raises for a `deflection_deg` outside them; `mfg.check()` turns the hinge to both (as
            far as all the surfaces on it allow) and finds where the surface hits the parts beside it, `asb.Trim` warns
            where a trim needs a deflection beyond them, and `asb.review()` shows how far the surface can still move.
            They may be unknowns of an `Opti`.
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
        if deflection_limits_deg is not None:
            self.deflection_limits_deg = _deflection_limits(deflection_limits_deg)

    deflection_limits_deg: tuple[Scalar, Scalar] | None = None  # Also for objects from files without them

    def __repr__(self) -> str:
        keys = [
            "name",
            "symmetric",
            "deflection_deg",
            "hinge_point",
        ]
        if not self.trailing_edge:
            keys += ["trailing_edge"]
        if self.deflection_limits_deg is not None:
            keys += ["deflection_limits_deg"]

        info = ", ".join([f"{k}={self.__dict__[k]}" for k in keys])

        return f"ControlSurface ({info})"


def _deflection_limits(limits) -> tuple[Scalar, Scalar]:
    """`ControlSurface(deflection_limits_deg=)` as a tuple (least, greatest), checked where they are known numbers."""
    try:
        least, greatest = limits
    except (TypeError, ValueError):
        raise TypeError(
            "`deflection_limits_deg` must be the least and the greatest deflection [deg], such as (-20, 25), "
            f"not {limits!r}."
        ) from None
    for x in (least, greatest):
        if isinstance(x, (str, bytes)) or (np.is_number(x) and not onp.issubdtype(onp.asarray(x).dtype, onp.number)):
            raise TypeError(f"`deflection_limits_deg` must be two numbers [deg], such as (-20, 25), not {limits!r}.")
    if np.is_number(least) and np.is_number(greatest) and not onp.all(onp.asarray(least) < onp.asarray(greatest)):
        raise ValueError(
            f"`deflection_limits_deg` must be the least deflection, then a greater one [deg], such as (-20, 25), "
            f"not {limits!r}."
        )
    return least, greatest


def _hinge_of(surface: ControlSurface) -> tuple:
    """
    The hinge of a control surface on its cross-section: its edge and its hinge point (a number, or the array itself).
    Surfaces on one hinge add up on each side, as the analyses deflect them, and turn only as far as all their
    `deflection_limits_deg` allow.
    """
    h = surface.hinge_point
    return surface.trailing_edge, float(onp.ravel(h)[0]) if np.is_number(h) and onp.size(h) == 1 else id(h)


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
