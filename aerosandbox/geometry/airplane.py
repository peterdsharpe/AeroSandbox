import functools
import itertools
from aerosandbox._files import _to_write
from aerosandbox._optional_packages import optional_package
from aerosandbox import AeroSandboxObject
from aerosandbox._renamed import old_keywords, renamed_arguments
from aerosandbox.tools._drawing_style import _drawing_style
from typing import Any, Literal, Mapping, Sequence, TYPE_CHECKING, TypeGuard, cast, overload
import aerosandbox.numpy as np
import numpy as onp
import aerosandbox.geometry.mesh_utilities as mesh_utils
from aerosandbox.geometry.mesh_utilities import _MeshMethod
from aerosandbox.geometry.airfoil import Airfoil
from aerosandbox.geometry.wing import Wing
from aerosandbox.geometry.fuselage import Fuselage
from aerosandbox.geometry.propulsor import Propulsor
from aerosandbox.geometry.parts import (
    Volume,
    Group,
    _PlacedParts,
    _is_as_given,
    _is_flat,
    _is_read_only,
    _placed_parts,
    _of_kind,
    _builds_volumes,
    _as_placed,
    _source,
    _walk,
)
from aerosandbox.common import _check_vectors, _make, _NoValue, _ReadOnlyList, _shape_of_vectors, _user_stacklevel
from aerosandbox.geometry._common import _check_kind
from aerosandbox.numpy.typing import Array, ArrayLike, Scalar, Vectorizable
from aerosandbox.numpy._dispatch import untraced
import copy
from pathlib import Path

if TYPE_CHECKING:
    from aerosandbox.geometry.wing import ControlSurface
    from aerosandbox.weights.mass_properties import MassProperties
    from aerosandbox.geometry.closed_surface import ClosedSurface
    from aerosandbox.propulsion.propeller import Propeller
    import matplotlib.axes
    from cadquery import Assembly
    from mpl_toolkits.mplot3d.axes3d import Axes3D
    from mpl_toolkits.mplot3d.axis3d import Axis as _Axis3D
    from aerosandbox.manufacturing.outputs.drawings import DrawingStyle, Sheet, _Paper


class Airplane(AeroSandboxObject):
    """
    An airplane, made of parts: wings, fuselages, propulsors, volumes, and groups of these.

    The parts are a tree (see the guide "Parts and frames"): each part has a `frame`, where it sits in its parent, and
    `parts`, which follow it. `airplane.parts` holds the parts as given; the parts of `wings=`, `fuselages=` and
    `propulsors=` sit at its root, as do those of `parts=`, in this order.

    `airplane.wings`, `.fuselages`, `.propulsors` and `.volumes` give the parts of one kind placed in airplane axes,
    with the mirror images of symmetric parts and their children: a tuple of read-only copies, also for an airplane
    without frames. Analyses, mass properties, drawings, meshes and exports read these. To change a part, change it
    in `airplane.parts`, or the one you gave.
    """

    # These follow the geometry, unless the user gives numbers: see `__getattr__()`
    s_ref: Scalar
    c_ref: Scalar
    b_ref: Scalar
    xyz_ref: Array  # The moment reference point [x, y, z], or points (..., 3) or a list of arrays for a batch

    main_wing: str | None = None  # Objects from old files don't have it

    def __init__(
        self,
        name: str | None = None,
        xyz_ref: np.ndarray | Sequence[float] | None = None,
        wings: Sequence[Wing] | None = None,
        fuselages: Sequence[Fuselage] | None = None,
        propulsors: Sequence[Propulsor] | None = None,
        s_ref: Scalar | None = None,
        c_ref: Scalar | None = None,
        b_ref: Scalar | None = None,
        analysis_specific_options: dict[type | str, dict[str, Any]] | None = None,
        *,
        main_wing: "Wing | str | None" = None,
        parts: Sequence | None = None,
    ):
        """
        Define a new airplane.

        Parameters
        ----------
        name : str | None
            Name of the airplane [optional]. It can help when debugging to give the airplane a
            sensible name.
        xyz_ref : np.ndarray | Sequence[float] | None
            The point [x, y, z] about which moments are computed. Set it to the center of gravity:
            the default is the origin, [0, 0, 0], and about another point, stability derivatives
            such as `Cma` and `Cnb` do not tell whether the airplane is stable.

            For several loading states, give a batch, which broadcasts with the operating point: points of shape
            (..., 3), or [x, y, z] with arrays, as `mass_props.xyz_cg` gives them (see `AeroBuildup`). `[]` is no
            point: then an analysis needs its own `xyz_ref`, and raises an error without one.

            (In a future version, this will be deprecated and replaced with `asb.MassProperties`.)
        wings : Sequence[Wing] | None
            A list of Wing objects that are a part of the airplane.
        fuselages : Sequence[Fuselage] | None
            A list of Fuselage objects that are a part of the airplane.
        propulsors : Sequence[Propulsor] | None
            A list of Propulsor objects that are a part of the airplane.
        s_ref : Scalar | None
            Reference area. If undefined, it is the area of the main wing (see `main_wing`) with the gap at the
            centerline of a symmetric wing whose root is off y = 0, `area(include_centerline_distance=True)`, as
            `b_ref`; or without any wings, that of the first fuselage, seen from above. It follows the geometry: if
            you change the wing, `airplane.s_ref` changes, too.
        c_ref : Scalar | None
            Reference chord. If undefined, it is the mean aerodynamic chord of the main wing without the gap,
            `mean_aerodynamic_chord()`, and follows the geometry.
        b_ref : Scalar | None
            Reference span. If undefined, it is the span of the main wing from tip to tip, with the gap,
            `span(include_centerline_distance=True)`, and follows the geometry.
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
            >>>         profile_drag_coefficient=0.01,
            >>>     )
            >>> }
        main_wing : Wing | str | None
            The wing that the reference area, chord, and span come from, or its name, which the airplane keeps as
            `airplane.main_wing`. If undefined, this is the first one.
        parts : Sequence | None
            Other parts at the root of the airplane, after those of `wings`, `fuselages` and
            `propulsors`: any of these, and volumes (`asb.Volume`) and groups (`asb.Group`).
        """
        ### Set defaults
        if name is None:
            name = "Untitled"
        if xyz_ref is None:
            xyz_ref = np.array([0.0, 0.0, 0.0])
        if wings is None:
            wings: list[Wing] = []
        if fuselages is None:
            fuselages: list[Fuselage] = []
        if propulsors is None:
            propulsors: list[Propulsor] = []
        if analysis_specific_options is None:
            analysis_specific_options = {}
        for argument, items, kind in (
            ("wings", wings, Wing),
            ("fuselages", fuselages, Fuselage),
            ("propulsors", propulsors, Propulsor),
        ):
            _check_kind(items, f"{argument}=", kind)

        ### Initialize
        self.name = name
        # One point is an array (3,) as given in version 4; a batch stays as given, as a list is never ambiguous
        if not (isinstance(xyz_ref, (list, tuple)) and len(xyz_ref) == 0):  # `[]` is none, as in version 4
            _check_vectors(xyz_ref)
        self.xyz_ref = np.array(xyz_ref) if _shape_of_vectors(xyz_ref) == () else xyz_ref
        self.parts = _editable([*wings, *fuselages, *propulsors, *(parts or [])])
        self.analysis_specific_options = analysis_specific_options

        if main_wing is not None:  # Its name, which the reference values follow, also in copies and files
            placed = self._read(Wing)
            given, main_wing = main_wing, placed[_index_of_wing(placed, main_wing, "main_wing")].name
            names = [w.name for w in placed]
            if isinstance(given, Wing) and names.count(main_wing) > 1:
                raise ValueError(
                    f"`main_wing`: the airplane keeps its main wing by its name, as `airplane.main_wing`, but "
                    f"{names.count(main_wing)} of its wings are named {main_wing!r}. Give each wing a name of its own. "
                    f"The names of its wings are: {names}."
                )
        self.main_wing = main_wing
        for key, value in (("s_ref", s_ref), ("c_ref", c_ref), ("b_ref", b_ref)):
            if value is not None:
                setattr(self, key, value)

        if main_wing is not None:
            self._get_main_wing()  # Checks that one wing has the name
        else:
            self._warn_if_the_first_wing_is_small()

    def __getattr__(self, name: str) -> Any:
        """Compute a reference value from the geometry as it is now, unless the user gave a number."""
        if name not in ("s_ref", "c_ref", "b_ref"):
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )
        wing = self._get_main_wing()
        if wing is not None:
            references = {
                "s_ref": lambda: wing.area(include_centerline_distance=True),
                "c_ref": wing.mean_aerodynamic_chord,
                "b_ref": lambda: wing.span(include_centerline_distance=True),
            }
        elif len(fuselages := self._read(Fuselage)) > 0:
            fuselage = fuselages[0]
            references = {
                "s_ref": fuselage.area_projected,
                "c_ref": fuselage.length,
                "b_ref": lambda: fuselage.area_projected() / fuselage.length(),
            }
        else:
            raise _NoValue(
                f"`{name}` was not provided, and the airplane has no wings or fuselages to compute it from. Set `{name}`."
            )
        return references[name]()

    # Files of AeroSandbox 4 have lists of these instead of `parts`; `aerosandbox.load()` puts them at the root
    _parts_of_old_files = ("wings", "fuselages", "propulsors")
    # What AeroSandbox 4.6 stored for the reference values, which now follow the geometry where they are read
    _derived_in_old_versions = ("_references_from_geometry", "_geometry_of_references")

    def __setstate__(self, state: dict) -> None:
        """Restore an airplane from a pickle or a copy, also one of AeroSandbox 4, whose parts were lists by kind."""
        if "parts" not in state:
            state = dict(state)
            parts = [
                part
                for name in self._parts_of_old_files
                for part in state.pop(name, None) or []
            ]
            state["parts"] = parts
        super().__setstate__(state)

    def _placed(self) -> "Airplane":
        """
        This airplane with its parts placed in airplane axes, as read-only copies, without frames or children; itself if
        they are already. It shares nothing that can change with this one. Every analysis gets its airplane so (see
        `AeroSandboxObject.__setattr__()`), so that it places the tree once.
        """
        parts = self.__dict__.get("parts", [])
        if type(parts) is _ReadOnlyList and all(_is_read_only(part) for part in parts):
            return self
        others = _make(Airplane)
        others.__dict__.update({k: v for k, v in vars(self).items() if k != "parts"})
        airplane = others.copy()
        airplane.__dict__["parts"] = _ReadOnlyList(_placed_parts(parts))
        return airplane

    def _view(self) -> "Airplane":
        """
        For reading only: this airplane with its parts in airplane axes, but without copies where placing changes none of
        their numbers (no frames, children, or mirror images), so that its parts may be those as given. Never give it
        to the user or to an analysis.
        """
        parts = self.__dict__.get("parts", [])
        if type(parts) is _ReadOnlyList:
            return self
        if not all(_is_as_given(part) for part in parts):
            return self._placed()
        view = _make(Airplane)
        view.__dict__.update(vars(self))
        view.__dict__["parts"] = _ReadOnlyList(parts)
        return view

    def _read(self, kind: type) -> tuple:
        """For reading only: the parts of a kind in airplane axes; see `_view()`."""
        parts = self.__dict__.get("parts", [])
        if type(parts) is not _ReadOnlyList and not all(
            _is_as_given(part) for part in parts
        ):
            return tuple(_placed_parts(parts, kind))
        return tuple(_of_kind(parts, kind))

    def _parts_of_kind(self, kind: type) -> tuple:
        parts = self.__dict__.get("parts", [])
        if type(parts) is _ReadOnlyList:  # Placed already
            return _PlacedParts(_of_kind(parts, kind))
        return _PlacedParts(_placed_parts(parts, kind))

    def _set_parts_of_kind(self, kind: type, parts) -> None:
        """
        Replace the parts of a kind, on an airplane without frames or children (as all of AeroSandbox 4's). The new ones
        take the place of the first old one, or without any, that of their kind: wings first, then fuselages, then
        propulsors, then the others.
        """
        name = f"{kind.__name__.lower()}s"
        _check_kind(parts, f"airplane.{name}", kind)
        if not _is_flat(self.parts):
            raise TypeError(
                f"`airplane.{name} = [...]` replaces the {name} of an airplane without frames or children, but this "
                "one has parts with frames or children, which would no longer follow their parents. Replace a part "
                "with its children, `airplane = airplane.replace(name, part)`, or change the parts as given, in "
                "`airplane.parts`."
            )
        parts = list(parts)

        def goes(part) -> bool:
            """Whether a part goes: one of this kind, or a placed structure whose volumes are of it."""
            return isinstance(part, kind) or _builds_volumes(part, kind)

        order = (Wing, Fuselage, Propulsor)

        def rank(of: type) -> int:
            return next((i for i, k in enumerate(order) if issubclass(of, k)), len(order))

        old = list(self.parts)
        first = next((i for i, part in enumerate(old) if goes(part)), None)
        kept = [part for part in old if not goes(part)]
        if first is None:
            at = next((i for i, part in enumerate(kept) if rank(type(part)) > rank(kind)), len(kept))
        else:
            at = sum(not goes(part) for part in old[:first])
        self.parts = _editable(kept[:at] + parts + kept[at:])

    @property
    def wings(self) -> tuple[Wing, ...]:
        """
        The wings, placed in airplane axes: a tuple of read-only copies. To change a wing, change it in `parts`.

        To replace all wings of an airplane without frames or children (as all of AeroSandbox 4's), set this to a list.
        On an airplane with them, this raises an error: replace a wing with its children (`airplane.replace()`), or
        change the parts as given, in `parts`.
        """
        return self._parts_of_kind(Wing)

    @wings.setter
    def wings(self, wings: Sequence[Wing]) -> None:
        self._set_parts_of_kind(Wing, wings)

    @property
    def fuselages(self) -> tuple[Fuselage, ...]:
        """The fuselages, placed in airplane axes: a tuple of read-only copies; see `wings`."""
        return self._parts_of_kind(Fuselage)

    @fuselages.setter
    def fuselages(self, fuselages: Sequence[Fuselage]) -> None:
        self._set_parts_of_kind(Fuselage, fuselages)

    @property
    def propulsors(self) -> tuple[Propulsor, ...]:
        """The propulsors, placed in airplane axes: a tuple of read-only copies; see `wings`."""
        return self._parts_of_kind(Propulsor)

    @propulsors.setter
    def propulsors(self, propulsors: Sequence[Propulsor]) -> None:
        self._set_parts_of_kind(Propulsor, propulsors)

    @property
    def volumes(self) -> tuple[Volume, ...]:
        """The volumes, placed in airplane axes: a tuple of read-only copies; see `wings`."""
        return self._parts_of_kind(Volume)

    @volumes.setter
    def volumes(self, volumes: Sequence[Volume]) -> None:
        self._set_parts_of_kind(Volume, volumes)

    def __dir__(self) -> list[str]:
        return [*super().__dir__(), "s_ref", "c_ref", "b_ref"]

    def _get_main_wing(self) -> Wing | None:
        """Return the wing that gives the reference values, if there are any wings."""
        wings = self._read(Wing)
        if self.main_wing is None:
            return wings[0] if len(wings) > 0 else None
        return wings[_index_of_wing(wings, self.main_wing, "main_wing")]

    def _with_fixed_references(self) -> "Airplane":
        """Return a copy that has the reference values as numbers, so that they no longer follow the geometry."""
        from aerosandbox.geometry.wing import _cached, _numbers_key

        airplane = self.copy()
        keys = ("s_ref", "c_ref", "b_ref")
        wing = None if all(key in vars(self) for key in keys) else self._get_main_wing()
        wing_key = None if wing is None else _numbers_key(wing)
        for key in keys:
            if key in vars(self) or wing_key is None:
                value = getattr(self, key)
            else:  # Kept while the main wing is numbers, for the next analyses
                value = onp.array(_cached((key, wing_key), functools.partial(getattr, self, key)))[()]
            setattr(airplane, key, value)
        return airplane

    def _small_first_wing(self) -> tuple[list[str], int] | None:
        """
        Where the reference values come by default from the first wing (no `main_wing`), and another wing is larger:
        the keys of the values it gives, and the index of the largest wing. Else None.
        """
        if self.main_wing is not None:
            return None
        keys = [key for key in ("s_ref", "c_ref", "b_ref") if key not in vars(self)]
        if not keys:
            return None
        wings = self._read(Wing)
        if len(wings) < 2:
            return None
        try:
            areas = [wing.area() for wing in wings]
        except ValueError:  # A wing without a span
            return None
        if np.is_symbolic(areas):
            return None
        areas = [np.max(np.get_value(area)) for area in areas]
        if max(areas) > areas[0] * (1 + 1e-6):  # Not for equal ones
            return keys, areas.index(max(areas))
        return None

    def _warn_if_the_first_wing_is_small(self) -> None:
        """Warn if the reference values come from a wing that is smaller than another one, such as a tail."""
        small = self._small_first_wing()
        if small is not None:
            keys, largest_index = small
            values = [{"s_ref": "area", "c_ref": "chord", "b_ref": "span"}[key] for key in keys]
            names = [wing.name for wing in self._read(Wing)]
            largest = names[largest_index]
            if names.count(largest) == 1:
                advice = f"Write `Airplane(..., main_wing={largest!r})` to use that one"
            else:
                advice = (
                    "Give each wing a name of its own, and the right one as `main_wing`"
                )
            # Point to the user's line, also if AeroSandbox reads the airplane from a file
            import warnings

            warnings.warn(
                f"The first wing, {names[0]!r}, gives the reference values ({', '.join(values)}), but {largest!r} is larger. "
                f"{advice}. If the first one is right, write its name.",
                stacklevel=_user_stacklevel(),
            )

    def __repr__(self):
        airplane = self._view()
        n_wings = len(airplane.wings)
        n_fuselages = len(airplane.fuselages)
        return (
            f"Airplane '{self.name}' "
            f"({n_wings} {'wing' if n_wings == 1 else 'wings'}, "
            f"{n_fuselages} {'fuselage' if n_fuselages == 1 else 'fuselages'})"
        )

    # TODO def add_wing(wing: 'Wing') -> None

    def _with_deflected_shape(self) -> "Airplane":
        """
        Return this airplane with its control surface deflections as a part of its shape.

        For drawings and exports only, as `_view()`: its parts may be those of this airplane. See
        `Wing._with_deflected_shape()`.
        """
        view = self._view()
        airplane = _make(Airplane)
        airplane.__dict__.update(vars(view))
        airplane.__dict__["parts"] = _ReadOnlyList(
            [part for part in view.parts if not isinstance(part, Wing)]
            + [new for wing in view.wings for new in wing._with_deflected_shape()]
        )
        return airplane

    def closed_surface(self, triangles: int = 20_000) -> "ClosedSurface":
        """
        Return the surface of the whole airplane as one closed mesh of triangles, for CFD, 3D printing, or a neural surrogate.

        Its points are functions of the airplane's dimensions: if these are PyTorch tensors, JAX arrays, or unknowns of
        an `asb.Opti`, so are the points, with their derivatives. It includes the wings (with deflected control surfaces)
        and the fuselages, but not the propulsors. Needs the package `manifold3d`.

        Experimental: its names, arguments and results may change in any 5.x release.

        Parameters
        ----------
        triangles : int
            About how many triangles the surface has. Each side of each airfoil gets at least 8 points, so for small
            numbers, the surface has more triangles.

        Returns
        -------
        ClosedSurface
            The surface: see `ClosedSurface` for its points, triangles, and parts, and to write it to a file.
        """
        airplane = self._view()
        from aerosandbox.geometry.closed_surface import ClosedSurface

        parts = [*airplane.wings, *airplane.fuselages]
        if not parts:
            raise ValueError("The airplane has no wings or fuselages to cover.")
        points = np.concatenate([part.mesh_body()[0] for part in parts])
        size = np.max(np.ptp(np.get_value(points), axis=0)) / 50
        # The number of triangles is about proportional to 1 / size^2
        for _ in range(3):
            n = sum(len(part._closed_skin(size)[0]) for part in parts)
            size *= (n / triangles) ** 0.5
        return ClosedSurface(self, size)

    def mesh_body(
        self,
        method: _MeshMethod = "quad",
        thin_wings=False,
        stack_meshes=True,
    ):
        """
        Return a surface mesh of the Airplane, in (points, faces) format.

        This is the shape without control deflections, as the analyses use it. (`draw()` and the exports show them.)

        For reference on this format, see the documentation in
        `aerosandbox.geometry.mesh_utilities`.

        Parameters
        ----------
        method
            The meshing method, passed on to the `mesh_body()` methods of the Wing and
            Fuselage components. One of "quad" or "tri".
        thin_wings
            Controls whether wings should be meshed as thin surfaces, rather than full 3D
            bodies.
        stack_meshes
            Controls whether the meshes should be merged into a single mesh or not.

            * If True, returns a (points, faces) tuple in standard mesh format.

            * If False, returns a list of (points, faces) tuples in standard mesh format.

        Returns
        -------
        tuple | list[tuple]
            A (points, faces) tuple in standard mesh format if `stack_meshes` is True; otherwise,
            a list of (points, faces) tuples in standard mesh format.
        """
        airplane = self._view()
        if thin_wings:
            wing_meshes = [
                wing.mesh_thin_surface(
                    method=method,
                )
                for wing in airplane.wings
            ]
        else:
            wing_meshes = [
                wing.mesh_body(
                    method=method,
                )
                for wing in airplane.wings
            ]

        fuse_meshes = [fuse.mesh_body(method=method) for fuse in airplane.fuselages]

        meshes = wing_meshes + fuse_meshes

        if stack_meshes:
            points, faces = mesh_utils.stack_meshes(*meshes)
            return points, faces
        else:
            return meshes

    def draw(
        self,
        backend: Literal["matplotlib", "pyvista", "plotly", "trimesh"] = "pyvista",
        thin_wings: bool = False,
        ax=None,
        use_preset_view_angle: Literal[
            "XY", "-XY", "XZ", "-XZ", "YZ", "-YZ", "left_isometric", "right_isometric"
        ]
        | None = None,
        set_background_pane_color: str | tuple[float, float, float] | None = None,
        set_background_pane_alpha: float | None = None,
        set_lims: bool = True,
        set_equal: bool = True,
        set_axis_visibility: bool | None = None,
        show: bool = True,
        show_kwargs: dict | None = None,
    ):
        """
        Produce an interactive 3D visualization of the airplane.

        Control surfaces are shown with their deflections (except for leading-edge devices).

        Parameters
        ----------
        backend : Literal["matplotlib", "pyvista", "plotly", "trimesh"]
            The visualization backend to use. Options are:

            * "matplotlib" for a Matplotlib backend
            * "pyvista" for a PyVista backend
            * "plotly" for a Plot.ly backend
            * "trimesh" for a trimesh backend
        thin_wings : bool
            A boolean that determines whether to draw the full airplane (i.e. thickened, 3D
            bodies), or to use a thin-surface representation for any Wing objects.
        ax
            The Matplotlib axis to draw on (only used with the "matplotlib" backend). Must be
            a 3D axis. If None, creates a new axis.
        show : bool
            A boolean that determines whether to display the object after plotting it. If
            False, the object is returned but not displayed. If True, the object is displayed
            and returned.

        Returns
        -------
        Any
            The plotted object, in its associated backend format. Also displays the object if
            `show` is True.
        """
        if show_kwargs is None:
            show_kwargs = {}

        airplane = self._with_deflected_shape()
        meshes = airplane.mesh_body(
            method="quad", thin_wings=thin_wings, stack_meshes=False
        )
        propulsor_meshes = [_mesh_propulsor(prop) for prop in airplane.propulsors]
        # What the air never sees, after the propulsors: triangles as quads with a repeated corner, to stack with them
        volume_meshes = [
            (np.get_value(points), np.concatenate([faces, faces[:, -1:]], axis=1))
            for points, faces in (volume.mesh() for volume in airplane.volumes)
        ]

        def get_color(component, default: str | None = None):
            # (Objects from old files may not have this attribute.)
            color = getattr(component, "color", None)
            return default if color is None else color

        if backend == "matplotlib":
            with _drawing_style():
                import matplotlib.pyplot as plt
                import aerosandbox.tools._pretty_plots as p
                from mpl_toolkits.mplot3d.art3d import Poly3DCollection

                if ax is None:
                    _, ax = p.figure3d(figsize=(8, 8), computed_zorder=False)

                else:
                    if not p.ax_is_3d(ax):
                        raise ValueError("`ax` must be a 3D axis.")

                plt.sca(ax)

                ### Set the view angle
                if use_preset_view_angle is not None:
                    p.set_preset_3d_view_angle(use_preset_view_angle)

                ### Set the background panes' color and alpha
                _style_panes(ax, set_background_pane_color, set_background_pane_alpha)

                points, faces = mesh_utils.stack_meshes(*meshes)
                if len(faces) > 0:
                    face_colors = [
                        get_color(component, default="lightgray")
                        for component, (_, component_faces) in zip(
                            [*airplane.wings, *airplane.fuselages], meshes
                        )
                        for _ in component_faces
                    ]
                    ax.add_collection(
                        Poly3DCollection(
                            points[faces],
                            facecolors=face_colors,
                            edgecolors=(0, 0, 0, 0.1),
                            linewidths=0.5,
                            alpha=0.8,
                            shade=True,
                        ),
                    )

                for prop, (prop_points, prop_faces) in zip(airplane.propulsors, propulsor_meshes):
                    if _has_blades(prop):  # Its blades, as the wings
                        ax.add_collection(
                            Poly3DCollection(
                                prop_points[prop_faces],
                                facecolors=get_color(prop, default="darkgray"),
                                edgecolors=(0, 0, 0, 0.1),
                                linewidths=0.5,
                                alpha=0.8,
                                shade=True,
                                zorder=4,
                            )
                        )
                        continue
                    ### End faces, and the sides in between (if any)
                    theta = np.linspace(0, 2 * np.pi, 60 + 1)
                    ends = [
                        np.stack(prop.get_disk_3D_coordinates(theta, l), axis=1)
                        for l in ([0] if prop.length == 0 else [0, 1])
                    ]
                    polygons = [end[:-1] for end in ends]
                    if len(ends) == 2:
                        a, b = ends
                        polygons.extend(np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1))

                    ax.add_collection(
                        Poly3DCollection(
                            polygons,
                            facecolors=get_color(prop, default="darkgray"),
                            edgecolors=(0, 0, 0, 0.2),
                            linewidths=0.5,
                            alpha=0.35,
                            shade=True,
                            zorder=4,
                        )
                    )

                for volume, (points, faces) in zip(airplane.volumes, volume_meshes):
                    ax.add_collection(
                        Poly3DCollection(
                            points[faces[:, :3]],
                            facecolors=get_color(volume, default="orange"),
                            edgecolors=(0, 0, 0, 0.15),
                            linewidths=0.3,
                            alpha=0.6,
                            shade=True,
                            zorder=5,
                        )
                    )

                if set_lims:
                    points, _ = mesh_utils.stack_meshes(*meshes, *propulsor_meshes)
                    ax.set_xlim(points[:, 0].min(), points[:, 0].max())
                    ax.set_ylim(points[:, 1].min(), points[:, 1].max())
                    ax.set_zlim(points[:, 2].min(), points[:, 2].max())

                if set_equal:
                    p.equal()

                if set_axis_visibility is not None:
                    if set_axis_visibility:
                        ax.set_axis_on()
                    else:
                        ax.set_axis_off()

                if show:
                    p.show_plot()

                return ax

        points, faces = mesh_utils.stack_meshes(
            *meshes, *propulsor_meshes, *volume_meshes
        )

        ### The color of each face (red, green, blue, and alpha, from 0 to 255), if any component has one
        components = [
            *airplane.wings,
            *airplane.fuselages,
            *airplane.propulsors,
            *airplane.volumes,
        ]
        face_colors = None
        if any(get_color(component) is not None for component in components):
            from matplotlib.colors import to_rgba

            face_colors = np.repeat(
                [
                    to_rgba(get_color(component, "lightgray"))
                    for component in components
                ],
                [len(mesh[1]) for mesh in (*meshes, *propulsor_meshes, *volume_meshes)],
                axis=0,
            )
            face_colors = np.round(255 * face_colors).astype("uint8")

        if backend == "plotly":
            from aerosandbox.visualization.plotly_Figure3D import Figure3D

            fig = Figure3D()
            show_kwargs = {"show": show, **show_kwargs}
            show = show_kwargs.pop("show")
            for f in faces:
                fig.add_quad(
                    (
                        points[f[0]],
                        points[f[1]],
                        points[f[2]],
                        points[f[3]],
                    ),
                    outline=False,
                )
            fig = fig.draw(show=False, **show_kwargs)
            if face_colors is not None:  # Each face is divided into two triangles
                fig.update_traces(
                    facecolor=[
                        f"rgba({r}, {g}, {b}, {a / 255})"
                        for r, g, b, a in np.repeat(face_colors, 2, axis=0)
                    ],
                    selector={"type": "mesh3d"},
                )
            if show:
                fig.show()
            return fig

        elif backend == "pyvista":
            with optional_package():
                import pyvista as pv

            fig = pv.PolyData(
                *mesh_utils.convert_mesh_to_polydata_format(points, faces)
            )
            show_kwargs = {
                "show_edges": True,
                "show_grid": True,
                **show_kwargs,
            }
            if face_colors is not None:
                fig.cell_data["color"] = face_colors
                show_kwargs = {"scalars": "color", "rgb": True, **show_kwargs}
            if show:
                fig.plot(**show_kwargs)
            return fig

        elif backend == "trimesh":
            with optional_package():
                import trimesh as tri

            if face_colors is not None:
                face_colors = np.concatenate([face_colors, face_colors])
            fig = tri.Trimesh(
                points,
                np.concatenate([faces[:, [0, 1, 2]], faces[:, [2, 3, 0]]]),
                face_colors=face_colors,
            )
            if show:
                fig.show(**show_kwargs)
            return fig
        else:
            raise ValueError("Bad value of `backend`!")

    @_drawing_style()
    def draw_wireframe(
        self,
        ax=None,
        color="k",
        thin_linewidth=0.2,
        thick_linewidth=0.5,
        fuselage_longeron_theta=None,
        use_preset_view_angle: Literal[
            "XY", "-XY", "XZ", "-XZ", "YZ", "-YZ", "left_isometric", "right_isometric"
        ]
        | None = None,
        set_background_pane_color: str | tuple[float, float, float] | None = None,
        set_background_pane_alpha: float | None = None,
        set_lims: bool = True,
        set_equal: bool = True,
        set_axis_visibility: bool | None = None,
        show: bool = True,
    ) -> "Axes3D":
        """
        Draw a wireframe of the airplane on a Matplotlib 3D axis.

        Control surfaces are shown with their deflections (except for leading-edge devices).

        Parameters
        ----------
        ax
            The axis to draw on. Must be a 3D axis. If None, creates a new axis.
        color
            The color of the wireframe.
        thin_linewidth
            The linewidth of the thin lines.
        thick_linewidth
            The linewidth of the thick lines.
        fuselage_longeron_theta
            The angular coordinates (in radians) at which fuselage longerons are drawn. If
            None, uses 8 evenly-spaced angles.

        Returns
        -------
        Axes3D
            The Matplotlib axis that was drawn on.
        """
        airplane = self._view()
        ### Set defaults
        if fuselage_longeron_theta is None:
            fuselage_longeron_theta = np.linspace(0, 2 * np.pi, 8 + 1)[:-1]

        import matplotlib.pyplot as plt
        import aerosandbox.tools._pretty_plots as p

        if ax is None:
            _, ax = p.figure3d(figsize=(8, 8), computed_zorder=False)

        else:
            if not p.ax_is_3d(ax):
                raise ValueError("`ax` must be a 3D axis.")

        plt.sca(ax)

        ### Set the view angle
        if use_preset_view_angle is not None:
            p.set_preset_3d_view_angle(use_preset_view_angle)

        ### Set the background panes' color and alpha
        _style_panes(ax, set_background_pane_color, set_background_pane_alpha)

        def plot_line(
            xyz: np.ndarray,
            symmetric: bool | None = False,
            color=color,
            linewidth=0.4,
            **kwargs,
        ):
            if symmetric:
                xyz = np.concatenate(
                    [xyz, np.array([[np.nan] * 3]), xyz * np.array([[1, -1, 1]])],
                    axis=0,
                )

            ax.plot(
                xyz[:, 0],
                xyz[:, 1],
                xyz[:, 2],
                color=color,
                linewidth=linewidth,
                **kwargs,
            )

        airplane = self._with_deflected_shape()

        ##### Wings, and the blades of propellers (`plot`: turned about the propeller's axis)
        def draw_wing(wing: Wing, color_to_use, plot=plot_line) -> None:
            ### LE and TE lines
            for xy in [
                (0, 0),  # Leading Edge
                (1, 0),  # Trailing Edge
            ]:
                plot(
                    np.stack(wing.mesh_line(x_nondim=xy[0], z_nondim=xy[1]), axis=0),
                    symmetric=wing.symmetric,
                    linewidth=thick_linewidth,
                    color=color_to_use,
                )

            ### Top and Bottom lines
            x = 0.4
            afs = [xsec.airfoil for xsec in wing.xsecs]
            thicknesses = np.array([af.local_thickness(x_over_c=x) for af in afs])

            plot(
                np.stack(
                    wing.mesh_line(
                        x_nondim=x, z_nondim=thicknesses / 2, add_camber=True
                    ),
                    axis=0,
                ),
                symmetric=wing.symmetric,
                linewidth=thin_linewidth,
                color=color_to_use,
            )
            plot(
                np.stack(
                    wing.mesh_line(
                        x_nondim=x, z_nondim=-thicknesses / 2, add_camber=True
                    ),
                    axis=0,
                ),
                symmetric=wing.symmetric,
                linewidth=thin_linewidth,
                color=color_to_use,
            )

            ### Airfoils
            for i, (xsec, xg, _, zg) in enumerate(
                zip(wing.xsecs, *wing._compute_frames())
            ):
                line_upper, line_lower = [
                    xsec.xyz_le + xsec.chord * coordinates @ np.stack([xg, zg])
                    for coordinates in (
                        xsec.airfoil.upper_coordinates(),
                        xsec.airfoil.lower_coordinates(),
                    )
                ]

                for line in [line_upper, line_lower]:
                    plot(
                        line,
                        symmetric=wing.symmetric,
                        linewidth=(
                            thick_linewidth
                            if i == 0 or i == len(wing.xsecs) - 1
                            else thin_linewidth
                        ),
                        color=color_to_use,
                    )

        for wing in airplane.wings:
            try:
                if wing.color is not None:
                    color_to_use = wing.color
                else:
                    color_to_use = color
            except AttributeError:
                color_to_use = color
            draw_wing(wing, color_to_use)

        ##### Fuselages
        for fuse in airplane.fuselages:
            try:
                if fuse.color is not None:
                    color_to_use = fuse.color
                else:
                    color_to_use = color
            except AttributeError:
                color_to_use = color

            ### Bulkheads
            perimeters_xyz = fuse._get_outlines(np.linspace(0, 2 * np.pi, 121))
            for i, perim in enumerate(perimeters_xyz):
                plot_line(
                    perim,
                    linewidth=(
                        thick_linewidth
                        if i == 0 or i == len(fuse.xsecs) - 1
                        else thin_linewidth
                    ),
                    color=color_to_use,
                )

            ### Centerline
            plot_line(
                np.stack(
                    fuse.mesh_line(y_nondim=0, z_nondim=0),
                    axis=0,
                ),
                linewidth=thin_linewidth,
                color=color_to_use,
            )

            ### Longerons
            for longeron in np.stack(
                fuse._get_outlines(np.array(fuselage_longeron_theta)), axis=1
            ):
                plot_line(
                    longeron,
                    linewidth=thick_linewidth,
                    color=color_to_use,
                )

        ##### Propulsors
        for prop in airplane.propulsors:
            try:
                if prop.color is not None:
                    color_to_use = prop.color
                else:
                    color_to_use = color
            except AttributeError:
                color_to_use = color

            shape: Propulsor | None = prop  # What is drawn as a disk or a cylinder
            if _has_blades(prop):  # Its blades, as wings, and its hub
                blade = prop._blade()
                lines: dict[float, list] = {}  # All blades' lines of each width, drawn at once
                for angle in prop._turns():
                    draw_wing(blade, color_to_use, plot=lambda xyz, angle=angle, p=prop, linewidth=0.4, **_: lines.setdefault(linewidth, []).append(
                        np.concatenate([p._turned(xyz, angle), np.full((1, 3), np.nan)])))  # fmt: skip
                for width, group in lines.items():
                    plot_line(np.concatenate(group), linewidth=width, color=color_to_use)
                shape = prop._hub(blade._skin_outlines()[0][:, 0])
            if shape is None:
                continue

            ### Disk
            if shape.length == 0:
                plot_line(
                    np.stack(shape.get_disk_3D_coordinates(), axis=1), color=color_to_use
                )
            ### Cylinder
            else:
                for l in [0, 1]:
                    theta = np.linspace(0, 2 * np.pi, 60 + 1)
                    plot_line(
                        np.stack(shape.get_disk_3D_coordinates(theta, l), axis=1),
                        color=color_to_use,
                    )
                for theta in np.linspace(0, 2 * np.pi, 8 + 1)[:-1]:
                    plot_line(
                        np.stack(
                            shape.get_disk_3D_coordinates(theta, np.array([0, 1])),
                            axis=1,
                        ),
                        linewidth=thin_linewidth,
                        color=color_to_use,
                    )

        ##### Volumes: the edges between faces that are not in one plane
        for volume in airplane.volumes:
            color_to_use = getattr(volume, "color", None) or "orange"
            points, faces = volume.mesh()
            plot_line(
                _edges(np.get_value(points), faces),
                linewidth=thin_linewidth,
                color=color_to_use,
            )

        if set_lims:
            points, _ = mesh_utils.stack_meshes(
                *airplane.mesh_body(stack_meshes=False),
                *[_mesh_propulsor(prop) for prop in airplane.propulsors],
            )
            ax.set_xlim(points[:, 0].min(), points[:, 0].max())
            ax.set_ylim(points[:, 1].min(), points[:, 1].max())
            ax.set_zlim(points[:, 2].min(), points[:, 2].max())

        if set_equal:
            p.equal()

        if set_axis_visibility is not None:
            if set_axis_visibility:
                ax.set_axis_on()
            else:
                ax.set_axis_off()

        if show:
            p.show_plot()

        return ax

    @overload
    def draw_three_view(
        self,
        axs: None = None,
        style: Literal["2d"] = "2d",
        show: bool = True,
        *,
        paper: "_Paper" = "letter",
        drawing_style: "DrawingStyle | None" = None,
    ) -> "Sheet": ...
    @overload
    def draw_three_view(
        self,
        axs: np.ndarray | None = None,
        *,
        style: Literal["3d", "shaded", "wireframe"],
        show: bool = True,
        paper: "_Paper" = "letter",
        drawing_style: "DrawingStyle | None" = None,
    ) -> np.ndarray: ...
    @overload
    def draw_three_view(
        self,
        axs: np.ndarray | None = None,
        style: Literal["2d", "3d", "shaded", "wireframe"] = "2d",
        show: bool = True,
        *,
        paper: "_Paper" = "letter",
        drawing_style: "DrawingStyle | None" = None,
    ) -> "Sheet | np.ndarray": ...
    def draw_three_view(
        self,
        axs: np.ndarray | None = None,
        style: Literal["2d", "3d", "shaded", "wireframe"] = "2d",
        show: bool = True,
        *,
        paper: "_Paper" = "letter",
        drawing_style: "DrawingStyle | None" = None,
    ) -> "Sheet | np.ndarray":
        """
        Draw a three-view of the airplane with Matplotlib, on a new figure.

        By default (`style="2d"`), the dimensioned three-view of a drawing package (`mfg.ThreeView`): the front, top and
        right-side views in third-angle projection, at a drafting scale, on a sheet of paper with a title block,
        dimensioned in mm, or in m for an airplane longer than 2 m (spans, chords, mean aerodynamic chords, dihedral,
        incidence, length and height), outlines at zero control deflection, the wings and fuselages in light colors by
        kind. For its center of gravity and static margin, and to set its scale, use `mfg.ThreeView` itself.

        With `style="3d"` (or `"shaded"`, the same), the four views of a 3D rendering: side, front, top and isometric,
        with control surfaces drawn deflected (except leading-edge devices); `"wireframe"` draws them as wireframes.

        Parameters
        ----------
        axs
            For a 3D style: a 2D numpy array of Matplotlib 3D axes, with shape at least (2, 2), to draw on. If None,
            creates a new figure with the required axes. Not for `style="2d"`.
        style : Literal["2d", "3d", "shaded", "wireframe"]
            "2d": the dimensioned three-view (the default); "3d" or "shaded": a shaded 3D rendering in four views;
            "wireframe": the same as wireframes.
        show : bool
            A Boolean of whether to show the figure after creating it, or to hold it so that
            the user can modify the figure further before showing.
        paper : str
            For `style="2d"`: the paper, one of `mfg.PAPER_SIZES` ("letter", "tabloid", "a4", "a3"), in landscape.
            Experimental: may change in any 5.x release.
        drawing_style : mfg.DrawingStyle | None
            For `style="2d"`: its units, colors, patterns and line widths (default: `mfg.DrawingStyle()`, its units
            chosen by the airplane's size). Experimental: may change in any 5.x release.

        Returns
        -------
        Sheet | np.ndarray
            For `style="2d"`, the `mfg.Sheet` drawn: its figure `sheet.fig`, its axes `sheet.ax` (in mm on the paper),
            its dimensions as data `sheet.dimensions` (a list of `mfg.Dimension`), and `sheet.save("three_view.pdf")`.
            Stable are that it draws the airplane, and `axs`, `style` and `show`; the looks of the drawing can change
            in any 5.x release. The type that it returns for `style="2d"`, `mfg.Sheet`, is experimental, as all of
            `aerosandbox.manufacturing`.

            For a 3D style, a 2D NumPy array of Matplotlib axes objects, with shape (2, 2). The axes are
            arranged as follows:

            * axs[0, 0]: Side view (from the left)
            * axs[0, 1]: Front view
            * axs[1, 0]: Top view
            * axs[1, 1]: Isometric view
        """
        import matplotlib.pyplot as plt

        if style not in ("2d", "3d", "shaded", "wireframe"):
            raise ValueError(f'`style` must be "2d", "3d", "shaded" or "wireframe", not {style!r}.')
        if style == "2d":
            if axs is not None:
                raise ValueError('`axs` is for the 3D styles; the 2D three-view draws on a sheet of its own.')
            from aerosandbox.manufacturing.outputs.drawings import ThreeView

            sheet = ThreeView(self, paper=paper, style=drawing_style).draw()
            if show:
                plt.show()
            return sheet
        style = "shaded" if style == "3d" else style

        with _drawing_style():
            import aerosandbox.tools._pretty_plots as p

            preset_view_angles = np.array(
                [["XZ", "-YZ"], ["XY", "left_isometric"]], dtype="O"
            )

            if axs is None:
                fig, axs = p.figure3d(
                    nrows=preset_view_angles.shape[0],
                    ncols=preset_view_angles.shape[1],
                    figsize=(8, 8),
                    computed_zorder=False,
                    layout="none",  # `subplots_adjust()` below places them
                )
            else:
                if not len(axs.shape) == 2:
                    raise ValueError(
                        f"`axs` must be a 2D array of axes; instead, it is: {axs}."
                    )
                if not axs.shape[0] >= preset_view_angles.shape[0]:
                    raise ValueError(
                        f"`axs` must have at least as many rows as preset_view_angles ({preset_view_angles.shape[0]})."
                    )
                if not axs.shape[1] >= preset_view_angles.shape[1]:
                    raise ValueError(
                        f"`axs` must have at least as many columns as preset_view_angles ({preset_view_angles.shape[1]})."
                    )

            for i in range(preset_view_angles.shape[0]):
                for j in range(preset_view_angles.shape[1]):
                    ax = axs[i, j]
                    preset_view = preset_view_angles[i, j]

                    if style == "shaded":
                        self.draw(
                            backend="matplotlib",
                            ax=ax,
                            set_axis_visibility=(
                                False if "isometric" in preset_view else None
                            ),
                            show=False,
                        )
                    elif style == "wireframe":
                        if preset_view == "XZ":
                            fuselage_longeron_theta = [np.pi / 2, 3 * np.pi / 2]
                        elif preset_view == "XY":
                            fuselage_longeron_theta = [0, np.pi]
                        else:
                            fuselage_longeron_theta = None

                        self.draw_wireframe(
                            ax=ax,
                            set_axis_visibility=(
                                False if "isometric" in preset_view else None
                            ),
                            fuselage_longeron_theta=fuselage_longeron_theta,
                            show=False,
                        )

                    p.set_preset_3d_view_angle(preset_view)
                    ax.locator_params(nbins=5)  # So that the tick labels do not touch

                    if preset_view == "XY" or preset_view == "-XY":
                        ax.set_zticks([])
                    if preset_view == "XZ" or preset_view == "-XZ":
                        ax.set_yticks([])
                    if preset_view == "YZ" or preset_view == "-YZ":
                        ax.set_xticks([])

            axs[1, 0].set_xlabel("$x_g$ [m]", labelpad=8)
            axs[1, 0].set_ylabel("$y_g$ [m]", labelpad=8)
            axs[0, 0].set_zlabel("$z_g$ [m]", labelpad=8)
            axs[0, 0].set_xticklabels([])
            axs[0, 1].set_yticklabels([])
            axs[0, 1].set_zticklabels([])

            plt.subplots_adjust(
                left=-0.08,
                right=1.08,
                bottom=-0.08,
                top=1.08,
                wspace=-0.38,
                hspace=-0.38,
            )

            if show:
                p.show_plot(
                    tight_layout=False,
                )

            return axs

    def is_entirely_symmetric(self):
        """
        Return whether all wings of the airplane are symmetric across the XZ-plane, with their control deflections.

        Fuselages and propulsors are not checked.

        Returns
        -------
        bool
            Whether all wings are entirely symmetric.
        """
        airplane = self._view()
        for wing in airplane.wings:
            if not wing.is_entirely_symmetric():
                return False

        # TODO add in logic for fuselages

        return True

    def aerodynamic_center(self, chord_fraction: float = 0.25):
        """
        Compute the approximate location of the aerodynamic center of the wing.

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

        Returns
        -------
        np.ndarray
            The (x, y, z) coordinates of the aerodynamic center of the airplane.
        """
        airplane = self._view()
        wing_areas = [wing.area(type="projected") for wing in airplane.wings]
        ACs = [wing.aerodynamic_center(chord_fraction) for wing in airplane.wings]

        wing_AC_area_products = [AC * area for AC, area in zip(ACs, wing_areas)]

        aerodynamic_center = sum(wing_AC_area_products) / sum(wing_areas)

        return aerodynamic_center

    def mass_properties(
        self,
        density: Scalar = 0.0,
        areal_density: Scalar = 0.0,
        linear_density: Scalar = 0.0,
    ) -> "MassProperties":
        """
        Compute the mass, center of gravity, and inertia of an airplane made of one material.

        This is the sum of `mass_properties()` of all wings and fuselages, with the same densities
        for each, and of all volumes, with their own masses. Where they overlap (e.g., a wing that
        passes through a fuselage, or a fuel tank in a wing), all count. Propulsors are not included.
        If the parts have different densities, add them up instead, as in the example. Without densities,
        an airplane with volumes is the sum of these, such as the parts of its structure.

        Parameters
        ----------
        density : Scalar
            Mass per volume of the inside of all wings and fuselages [kg/m^3], e.g., of solid foam.
        areal_density : Scalar
            Mass per area of their skin [kg/m^2].
        linear_density : Scalar
            Mass per length along the quarter-chord line of each wing, and along the center line of
            each fuselage [kg/m].

        Returns
        -------
        MassProperties
            The mass properties, in geometry axes. To add other parts, use `+`.

        Examples
        --------
        >>> airplane.mass_properties(density=20)  # An airplane of solid foam
        >>>
        >>> # Different densities for different parts, with a point mass for the battery
        >>> mass_props = (
        >>>     sum(wing.mass_properties(density=20) for wing in airplane.wings)
        >>>     + sum(fuse.mass_properties(areal_density=0.4) for fuse in airplane.fuselages)
        >>>     + asb.MassProperties(mass=0.3, x_cg=0.15)
        >>> )
        """
        airplane = self._view()
        components = [*airplane.wings, *airplane.fuselages]
        if not components and not airplane.volumes:
            raise ValueError(
                f"Airplane '{self.name}' has no wings, fuselages or volumes to compute the mass of."
            )
        volumes = [volume.mass_properties() for volume in airplane.volumes]
        if volumes and all(
            isinstance(d, (int, float)) and d == 0
            for d in (density, areal_density, linear_density)
        ):
            # Without densities, wings and fuselages have no mass: the airplane is its volumes, unless these have none
            total = functools.reduce(lambda a, b: a + b, volumes)
            if not components or not (isinstance(total.mass, (int, float)) and total.mass == 0):
                return total
        return functools.reduce(
            lambda a, b: a + b,
            [
                component.mass_properties(
                    density=density,
                    areal_density=areal_density,
                    linear_density=linear_density,
                )
                for component in components
            ]
            + volumes
        )

    def signed_distance(self, points: ArrayLike, **kwargs) -> np.ndarray:
        """
        Return how far points are from the surface: positive outside of the airplane, and negative inside.

        With this, an optimizer can fit things into an airplane, or keep things away from it. A point is inside of the
        airplane if it is inside of any wing, fuselage, or propulsor, as placed in airplane axes (`airplane.wings`, ...).
        Each of these has this method, too. Volumes (`airplane.volumes`) don't count: they are what one fits inside.

        This is the exact distance to the surface that `mesh_body()` approaches with many points: of a wing, the
        airfoils of its cross-sections (Kulfan airfoils by their formula; others by the spline through their
        coordinates that `Airfoil.repanel()` makes), joined by straight lines; of a fuselage, its superellipses,
        joined the same way; of a propulsor, its cylinder; and flat faces at ends and steps. Against meshes with 400
        points around each cross-section, it differs by at most 0.012% of the size of the part (their own error),
        near and far, inside and outside, with no point on the wrong side, also at noses, tips, winglets, wings that
        fold back, tilted cross-sections, and airfoils as thin as a plate (which have no inside).

        * The distance has kinks where two points of the surface are as close: inside, midway between two walls (such
          as the upper and the lower skin of a wing), and along edges (of flat ends, of blunt trailing edges, between
          sections, and where parts meet). An optimizer can stall where a constraint is active at a kink. Most often,
          that is the rim of a flat end: to fit things inside a part, use `part.signed_distance(points,
          split_ends=True)`, three constraints that are smooth there (see `Wing.signed_distance()`); this method
          doesn't take it, as the union of parts can't be split. See the guide "Does it fit?".

        * The distance is the smallest of those of its parts, so it also has a kink where two parts are equally near a
          point, such as a point between a wing and the fuselage, or between the two halves of a tail. To keep things
          away from the airplane, constrain each part instead, which says the same and is smooth there:

            >>> tips = np.array([[-0.25, 0.15, 0.0], [-0.25, -0.15, 0.0]])  # Of a propeller
            >>> parts = [*airplane.wings, *airplane.fuselages, *airplane.propulsors]
            >>> opti.subject_to([part.signed_distance(tips) >= 0.05 for part in parts])

          To fit a thing inside, choose the part that holds it, and constrain the distance to that part only, as for
          `wing` in the example below: inside the union of parts is inside of one of them, a choice that the optimizer
          can't make. A symmetric wing whose halves are apart, such as a V-tail with a gap at its root, has the same
          kink on the XZ plane between its halves. To constrain each half, take `half = wing.copy()`, set
          `half.symmetric = False`, and use `half.signed_distance(points)` and `half.signed_distance(points *
          np.array([1, -1, 1]))`.

        * An optimizer sees only the points that you give, and a curved surface can come closer between them. So check
          a grid of points on each face of a box, not only its corners. For boxes with centers `c` and sizes `s`,
          both of shape (n, 3):

            >>> c, s = np.array([[0.05, 0.1, 0.0]]), np.array([[0.04, 0.03, 0.01]])
            >>> u = np.linspace(-0.5, 0.5, 4)
            >>> grid = np.stack(np.meshgrid(u, u, u, indexing="ij"), axis=-1).reshape(-1, 3)
            >>> grid = grid[np.max(np.abs(grid), axis=1) == 0.5]  # On the faces
            >>> points = c[:, None, :] + s[:, None, :] * grid  # (box, point, 3)

        * Inside of two parts that overlap, the depth is that in the deeper one, and the true one can be larger.

        * Points must have the shape (..., 3), and a fuselage needs two cross-sections at least; else, this raises a
          `ValueError`. The coordinates of airfoils other than Kulfan airfoils must be numbers, and Kulfan airfoils
          need N1 = 0.5 and N2 = 1; else, this raises a `NotImplementedError`.

        * Control surfaces count as not deflected.

        * The derivatives are exact, the second ones too, as an optimizer such as IPOPT uses them. In an `Opti`, the
          search for the closest points runs in NumPy each time the optimizer asks for values, outside of CasADi's
          graph.

        Parameters
        ----------
        points : ArrayLike
            Points in geometry axes [m], as an array of shape (..., 3).
        Returns
        -------
        np.ndarray
            The distances [m], as an array of shape (...).

        Examples
        --------
        >>> battery = opti.variable(init_guess=[0.05, 0.1, 0.0])  # Its center
        >>> signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        >>> corners = battery + np.array([0.02, 0.015, 0.005]) * signs
        >>> opti.subject_to(wing.signed_distance(corners) <= -0.002)  # Below 2 mm of skin
        >>> tips = np.array([[-0.25, 0.15 * np.cos(a), 0.15 * np.sin(a)] for a in np.linspace(0, 6, 12)])
        >>> opti.subject_to(airplane.signed_distance(tips) >= 0.05)
        """
        if kwargs:
            raise TypeError(
                f"Airplane.signed_distance() takes no {', '.join(map(repr, kwargs))}: an airplane is the union of its "
                f"parts, whose distances can't be split. Give it to the signed_distance() of a part, such as "
                f"airplane.fuselages[0].signed_distance(points, split_ends=True)."
            )
        parts = [*self.wings, *self.fuselages, *self.propulsors]
        if not parts:
            raise ValueError(
                f"Airplane '{self.name}' has no wings, fuselages, or propulsors to compute a distance to."
            )
        return np.min(
            np.stack([part.signed_distance(points) for part in parts]), axis=0
        )

    @renamed_arguments
    def with_control_deflections(
        self, *, deflections_deg: Mapping[str, Vectorizable]
    ) -> "Airplane":
        """
        Return a copy of the airplane with the specified control surface deflections applied.

        Parameters
        ----------
        deflections_deg : Mapping[str, Vectorizable]
            A dictionary mapping control surface names to deflections.

            * Keys: Control surface names. A name that no control surface has is an error.

            * Values: Deflections, in degrees. Downwards-positive, following typical
              convention.

        Returns
        -------
        Airplane
            A copy of the airplane with the specified control surface deflections applied.
        """
        names = [
            name
            for wing in self._read(Wing)
            for name in wing.get_control_surface_names()
        ]
        unknown = [name for name in deflections_deg if name not in names]
        if unknown:
            raise ValueError(
                f"The airplane '{self.name}' has no control surface with the name "
                f"{', '.join(repr(n) for n in unknown)}. "
                f"It has: {', '.join(repr(n) for n in dict.fromkeys(names)) or 'none'}."
            )

        surfaces = self._control_surfaces()
        return self._with_deflections(
            {i: deflections_deg[s.name] for i, s in enumerate(surfaces) if s.name in deflections_deg}
        )

    def _control_surfaces(self) -> list["ControlSurface"]:
        """The control surfaces of the wings as given (not their placed copies), in the order of the tree of parts."""
        return _control_surfaces_of(self.parts)

    def _with_deflections(self, deflections_deg: dict[int, Any]) -> "Airplane":
        """A copy of the airplane, with the deflection `deflections_deg[i]` of the i-th of `_control_surfaces()`."""
        deflected_airplane = self.copy()
        parts = deflected_airplane.parts
        is_placed = type(parts) is _ReadOnlyList
        if is_placed:  # Its read-only wings get copies that can change, which are placed, too
            parts = [part.copy() if isinstance(part, Wing) else part for part in parts]
        surfaces = _control_surfaces_of(parts)
        for i, deflection in deflections_deg.items():
            surfaces[i].deflection_deg = deflection

        if is_placed:
            deflected_airplane.__dict__["parts"] = _ReadOnlyList(
                [_as_placed(new, old) for new, old in zip(parts, self.parts)]
            )
        return deflected_airplane

    def find(self, name: str) -> "Wing | Fuselage | Propulsor | Volume | Group":
        """
        Return the part of the airplane that has this name, from the whole tree of parts, children included.

        It is the part as given, so changing it changes the airplane. On an airplane that an analysis has
        (`analysis.airplane`), the parts are read-only copies in airplane axes, and a symmetric part's children (and the
        mirror image of a symmetric fuselage, propulsor or volume) are parts of their own, of the same name: change a
        `copy()` of one, and give it to `replace()`.

        Parameters
        ----------
        name : str
            The name of the part. Exactly one part of the airplane must have it.

        Returns
        -------
        Wing | Fuselage | Propulsor | Volume | Group
            The part, with its frame and its children.
        """
        parts = list(_walk(self.parts))
        names = [getattr(part, "name", None) for part in parts]
        if names.count(name) != 1:
            raise ValueError(
                f"`name` must be the name of one part of the airplane, but {names.count(name)} have the name "
                f"{name!r}. The names are: {names}."
            )
        return parts[names.index(name)]

    def replace(
        self, name: str, part: "Wing | Fuselage | Propulsor | Volume | Group"
    ) -> "Airplane":
        """
        Return a copy of the airplane in which a copy of `part` takes the place of the part of this name (see `find()`).

        The whole subtree is replaced: the old part goes with all of its children, such as the parts attached `On` it,
        and the new part comes with its own children, under the old part's parent. If the new part has no `frame`, it
        gets the old part's, so it sits where the old one sat. This airplane, and `part`, stay as they are; the copy
        shares the variables of an `Opti` with them, as `copy()` does.

        In an optimization, choose the part where the problem is built rather than replace it afterwards: the variables
        of a replaced part are left in the problem, with no effect (`opti.check()` lists them).

        Parameters
        ----------
        name : str
            The name of the part to replace. Exactly one part of the airplane must have it.
        part : Wing | Fuselage | Propulsor | Volume | Group
            The new part, with its children.

        Returns
        -------
        Airplane
            A copy of the airplane with the new part. On an airplane that an analysis has (`analysis.airplane`), whose
            parts are placed in airplane axes without children, only the part of that name goes, and the parts that hung
            from it stay, as parts of their own. The copy is not placed: its parts are copies that can change, in
            airplane axes, and an analysis places them again.

        Examples
        --------
        >>> larger = airplane.find("Horizontal Stabilizer").copy()
        >>> for xsec in larger.xsecs:
        >>>     xsec.chord *= 1.2
        >>> variant = airplane.replace("Horizontal Stabilizer", larger)  # `airplane` is as it was
        """
        airplane = self.copy()
        if type(airplane.parts) is _ReadOnlyList:  # Placed: parts that can change
            airplane.parts = _editable(airplane.parts)
        old = airplane.find(name)
        new = part.copy()
        if getattr(new, "frame", None) is None:
            new.frame = getattr(old, "frame", None)
        for holder in (airplane, *_walk(airplane.parts)):
            siblings = getattr(holder, "parts", ())
            if any(sibling is old for sibling in siblings):  # A new list: `parts` may be a tuple
                holder.parts = [new if sibling is old else sibling for sibling in siblings]
        return airplane

    def generate_cadquery_geometry(
        self,
        minimum_airfoil_TE_thickness: float = 0.001,
        fuselage_tol: float = 1e-4,
        split_leading_edge: bool = True,
    ) -> "Assembly":
        """
        Use the CADQuery library (OpenCASCADE backend) to generate a 3D CAD model of the airplane.

        Each wing (or each half of a symmetric wing) and each fuselage becomes a solid. (A wing
        with a step, e.g., in chord or at the end of a deflected control surface, becomes one
        part with several solids that touch each other; a wing of no thickness, such as a flat plate,
        becomes a sheet of its surface, with a warning; and a pointed tip ends in a vertex.) Each
        propeller (`asb.Propeller`) becomes its blades, lofted as wings are, and its hub (drawn, not designed; see
        `Propeller.mesh_body()`), and each other propulsor a
        solid cylinder, or a circular face if its length is 0. All dimensions are in millimeters, the
        default unit of STEP files.

        Control surfaces are shown with their deflections (except for leading-edge devices).

        The outlines of cross-sections are smooth curves, except at corners: those of airfoils such as a flat plate, and
        those of diamond-shaped and boxy fuselages.

        Parameters
        ----------
        minimum_airfoil_TE_thickness : float
            The minimum thickness of the trailing edge of the airfoils, as a fraction of each
            airfoil's chord. This will be enforced by thickening the trailing edge of the
            airfoils if necessary. This is useful for avoiding numerical issues in CAD
            software that can arise from extremely thin (i.e., <1e-6 meters) trailing edges.
            Lofts between airfoils with a sharp trailing edge are often invalid solids, so
            keep this above 0.
        fuselage_tol : float
            The geometric tolerance (meters) to use when generating the fuselage geometry.
            Fuselage cross-sections whose width or height is below this value are enlarged to
            this value, to avoid degenerate (point-like) cross-sections; a pointed end (of no width
            and no height) is a vertex instead.
        split_leading_edge : bool
            Whether to split each airfoil's outline at the leading edge into separate upper
            and lower splines. If False, the solids have the right shape, but the volume and
            mass properties that OpenCASCADE computes for wings can be far too low (by up to
            about 40%, depending on the airfoil).

        Returns
        -------
        "Assembly"
            A CADQuery Assembly object containing the CAD parts of the airplane as named
            parts.
        """
        airplane = self._view()
        with optional_package():
            import cadquery as cq

        assembly = cq.Assembly()

        def add_to_assembly(part, name):
            unique_name = name
            for i in itertools.count(start=1):
                if unique_name not in assembly:
                    break
                unique_name = f"{name}_{i}"
            assembly.add(part, name=unique_name)

        from aerosandbox.geometry._cad import flat_text, fuselage_surface, wing_surface

        # Default STEP units are mm, and OpenCASCADE's tolerances are absolute (1e-7), so the solids are built in mm.
        for wing in self._with_deflected_shape().wings:
            # DRY cleanup: set Wing.DEFAULT_NAME to "Untitled"
            name = "wing" if wing.name == "Untitled" else wing.name
            surface = wing_surface(wing, "spline", minimum_airfoil_TE_thickness, split_leading_edge, measure=False)
            if surface.flat:  # Its sheet is in the assembly
                import warnings

                warnings.warn(f"Wing '{name}': {flat_text(surface.flat)}.", stacklevel=_user_stacklevel())
            for part in surface.solids:
                add_to_assembly(part, name)

        for fuse in airplane.fuselages:
            add_to_assembly(
                fuselage_surface(fuse, fuselage_tol).solids[0],
                "fuselage" if fuse.name == "Untitled" else fuse.name,
            )

        for prop in airplane.propulsors:
            if _has_blades(prop):  # Its blades, lofted as wings are, and its hub (drawn, not designed), together one part
                blade_wing = prop._blade()
                (blade,) = wing_surface(blade_wing, "spline", minimum_airfoil_TE_thickness, split_leading_edge, measure=False).solids
                axis = [cq.Vector(*(1000 * float(x) for x in prop.xyz_c + k * prop.compute_frame()[0])) for k in (0, 1)]
                blades = [blade.rotate(*axis, angle) for angle in prop._turns()]
                hub = prop._hub(blade_wing._skin_outlines()[0][:, 0])
                if hub is None:
                    part = cq.Compound.makeCompound(blades)
                else:  # The blades' roots end inside it: one solid
                    part = cq.Solid.makeCylinder(1000 * hub.radius, 1000 * hub.length, pnt=cq.Vector(*(1000 * float(x) for x in hub.xyz_c)),
                                                 dir=cq.Vector(*(float(x) for x in hub.compute_frame()[0]))).fuse(*blades).clean()  # fmt: skip
                add_to_assembly(part, "propulsor" if prop.name == "Untitled" else prop.name)
                continue
            center = cq.Vector(*(1000 * float(x) for x in prop.xyz_c))
            normal = cq.Vector(*(float(x) for x in prop.compute_frame()[0]))
            radius = 1000 * float(prop.radius)

            if prop.length == 0:
                part = cq.Face.makeFromWires(
                    cq.Wire.makeCircle(radius, center=center, normal=normal)
                )
            else:
                part = cq.Solid.makeCylinder(
                    radius, 1000 * float(prop.length), pnt=center, dir=normal
                )

            add_to_assembly(part, "propulsor" if prop.name == "Untitled" else prop.name)

        return assembly

    def export_cadquery_geometry(
        self,
        filename: Path | str,
        minimum_airfoil_TE_thickness: float = 0.001,
        split_leading_edge: bool = True,
    ) -> None:
        """
        Export the airplane geometry to a STEP file.

        Control surfaces are shown with their deflections (except for leading-edge devices).

        Parameters
        ----------
        filename : Path | str
            The filename to export to. Should include the ".step" extension.
        minimum_airfoil_TE_thickness : float
            The minimum thickness of the trailing edge of the airfoils, as a fraction of each
            airfoil's chord. This will be enforced by thickening the trailing edge of the
            airfoils if necessary. This is useful for avoiding numerical issues in CAD
            software that can arise from extremely thin (i.e., <1e-6 meters) trailing edges.
        split_leading_edge : bool
            Whether to split each airfoil's outline at the leading edge into separate upper
            and lower splines. If False, the solids have the right shape, but the volume and
            mass properties that OpenCASCADE computes for wings can be far too low (by up to
            about 40%, depending on the airfoil).

        Returns
        -------
        None
            None, but exports the airplane geometry to a STEP file.
        """
        assembly = self.generate_cadquery_geometry(
            minimum_airfoil_TE_thickness=minimum_airfoil_TE_thickness,
            split_leading_edge=split_leading_edge,
        )
        assembly.export(str(_to_write(filename)))

    @classmethod
    def from_AVL(
        cls, path: Path | str, airfoils: Mapping[str, Airfoil] | None = None
    ) -> "Airplane":
        """
        Read an airplane from an AVL input file (`.avl`).

        If AeroSandbox cannot represent something in the file, one warning lists it with its line
        numbers.

        Examples
        --------
        >>> airplane = asb.Airplane.from_AVL("my_airplane.avl")
        >>> airplane.draw_three_view()
        >>> aero = asb.VortexLatticeMethod(
        >>>     airplane=airplane,
        >>>     op_point=asb.OperatingPoint(velocity=20, alpha_deg=4),
        >>> ).run()

        Parameters
        ----------
        path : Path | str
            The path of the `.avl` file. The files that it refers to (airfoils, bodies) are looked up
            relative to its folder.

            AVL files can use any unit of length. If there is a mass file next to the `.avl` file
            with the same name (`my_airplane.mass`), its `Lunit` is used, as in AVL, to convert the
            airplane to meters. Otherwise, all lengths stay as they are in the file. To read the
            masses, use `asb.MassProperties.from_AVL("my_airplane.mass")`.
        airfoils : Mapping[str, Airfoil] | None
            Airfoils to use instead of airfoil files, by the name of the file without its extension;
            for example, `{"ag35": asb.Airfoil("ag35")}`. If a file is missing and not given here,
            AeroSandbox's own airfoil of that name is used, with a warning.

        Returns
        -------
        Airplane
            The airplane.

            * A surface with `YDUPLICATE 0` becomes one symmetric wing; one that is mirrored about
              another plane becomes two wings. A body becomes a fuselage with circular cross-sections.
              Sections without an airfoil become flat plates ("naca0000"), as in AVL.

            * Control surfaces have the names of AVL's control variables, and no deflection (except in files that
              AeroSandbox wrote, which give its deflection and its `deflection_limits_deg` in a comment). Set it with `airplane.with_control_deflections(deflections_deg={"elevator": -3})`.

            * What only AVL uses, such as the numbers of vortices, `CLAF`, and `CDCL`, goes into
              the `analysis_specific_options` for `asb.AVL`.
        """
        from aerosandbox.geometry.airplane_readers import read_AVL

        return read_AVL(path, airfoils)

    @classmethod
    def from_XFLR5(
        cls, path: Path | str, airfoils: Mapping[str, Airfoil] | None = None
    ) -> "Airplane":
        """
        Read an airplane from an XFLR5 plane file (`.xml`).

        To make such a file in XFLR5, export the plane to an XML file. (Project files, `.xfl`, can't be
        read.)

        If AeroSandbox cannot represent something in the file, one warning lists it with its line
        numbers.

        Examples
        --------
        >>> airplane = asb.Airplane.from_XFLR5(
        >>>     "my_glider.xml",
        >>>     airfoils={"My Foil": asb.Airfoil("my_foil", coordinates="foils/my_foil.dat")},
        >>> )

        Parameters
        ----------
        path : Path | str
            The path of the `.xml` file.
        airfoils : Mapping[str, Airfoil] | None
            The airfoils, by their names in XFLR5, as the file has only their names. Those that are not
            given here are looked up in the `*.dat` files in the folder of the `.xml` file (by the name
            of the file, or by the title in its first line), and then in AeroSandbox's database. Case,
            spaces, hyphens and underscores make no difference.

        Returns
        -------
        Airplane
            The airplane, in meters. Its `xyz_ref` is the center of gravity, if the file has masses; to
            read the masses, use `asb.MassProperties.from_XFLR5()`.

            Descriptions, colors, and the numbers and distributions of panels are not read.
        """
        from aerosandbox.geometry.airplane_readers import read_XFLR5

        return read_XFLR5(path, airfoils)[0]

    @classmethod
    def from_OpenVSP(cls, path: Path | str, scale: float = 1.0) -> "Airplane":
        """
        Read an airplane from an OpenVSP model (`.vsp3`). OpenVSP does not need to be installed.

        If AeroSandbox cannot represent something in the file, one warning lists it with the names of the
        parts.

        Experimental: its names, arguments and results may change in any 5.x release.

        Examples
        --------
        >>> airplane = asb.Airplane.from_OpenVSP("c130.vsp3", scale=0.3048)  # The model is in feet
        >>> airplane.draw_three_view()

        Parameters
        ----------
        path : Path | str
            The path of the `.vsp3` file.
        scale : float
            The length of the model's unit, in meters, such as 0.3048 for a model in feet. The file does not
            say which unit it uses, so check the result, for example with `airplane.wings[0].span()`.

        Returns
        -------
        Airplane
            The airplane, in meters.

            * Wings have straight edges between their cross-sections, and the airfoils of the model. A wing with
              a mirror image about the airplane's symmetry plane becomes one symmetric wing. Other copies become
              wings of their own.

            * Bodies become fuselages. Their cross-sections become superellipses with the same width, height, and
              area. Where OpenVSP's smooth skin is curved, there are more cross-sections than in the model.

            * Propellers become disks.

            * Control surfaces, hollow bodies such as nacelles, meshes, and parts made by scripts are left out,
              with a warning. Colors, masses, and the settings of OpenVSP's analyses are not read.
        """
        from aerosandbox.geometry.openvsp_io._vsp3 import read_vsp3

        return read_vsp3(path, scale)

    def export_AVL(self, filename, include_fuselages: bool = True):
        """
        Export this airplane's geometry to an AVL input file.

        Control surfaces become AVL's control variables, in degrees. All with the same name are one control, such as a flap
        that spans several sections. AVL files can't contain deflections, so set them in AVL: in the menu OPER, `d1 d1 10`
        deflects the first control by 10 degrees. (`from_AVL()` reads those of AeroSandbox from a comment, with `deflection_limits_deg`.)

        Parameters
        ----------
        filename
            The filepath to write the AVL input file to. Auxiliary files (airfoil files, and
            fuselage geometry "BFILEs", if any) are written alongside it as `<filename>.af0`,
            `<filename>.fuse0`, etc.
        include_fuselages : bool
            If True, includes all of `Airplane.fuselages` in the export (as AVL BODYs, via BFILEs).

        Returns
        -------
        None
            None (writes the file(s) to disk).
        """
        # TODO include option for mass file export as well
        # Use MassProperties.export_AVL_mass...

        from aerosandbox.aerodynamics.aero_3D.avl import AVL

        airplane = self
        if not include_fuselages:
            airplane = self._placed().copy()  # Without frames or children, so that its fuselages can go
            airplane.fuselages = []

        # No flight condition (`op_point=None`): only the geometry is written
        avl = AVL(airplane=airplane, op_point=None, xyz_ref=self.xyz_ref)
        avl.write_avl(filepath=filename, _for_export=True)

    def export_XFLR(self, *args, **kwargs) -> str:
        """
        Export the airplane geometry to an XFLR5 `.xml` file.

        Deprecated alias for `Airplane.export_XFLR5_xml()`; see that method for documentation.

        Returns
        -------
        str
            Same return as `Airplane.export_XFLR5_xml()`.
        """
        import warnings

        warnings.warn(
            "`Airplane.export_XFLR()` has been renamed to `Airplane.export_XFLR5_xml()`, to clarify\n"
            "that it exports to XFLR5's XML format, not to a XFL file.\n"
            "\n"
            "Please update your code to use `Airplane.export_XFLR5_xml()` instead.\n"
            "\n"
            "The old name works until version 6.",
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )
        return self.export_XFLR5_xml(*args, **kwargs)

    @old_keywords(mainwing="main_wing")
    def export_XFLR5_xml(
        self,
        filename: Path | str,
        mass_props: "MassProperties | None" = None,
        include_fuselages: bool = False,
        main_wing: Wing | str | None = None,
        elevator: Wing | str | None = None,
        fin: Wing | str | None = None,
    ) -> str:
        """
        Export the airplane geometry to an XFLR5 `.xml` file.

        To import the `.xml` file into XFLR5, go to File -> Import -> Import from XML.

        Parameters
        ----------
        filename : Path | str
            The filename to export to. Should include the ".xml" extension.
        mass_props : MassProperties | None
            The MassProperties object to use when exporting the airplane. If not specified,
            will default to a 1 kg point mass at the origin.

            - Note: XFLR5 does not natively support user-defined inertia tensors, so we have
              to synthesize an equivalent set of point masses to represent the inertia tensor.
        include_fuselages : bool
            Whether to include fuselages in the export.
        main_wing : Wing | str | None
            The main wing of the airplane. If not specified, will default to the wing that
            `Airplane.main_wing` names, or else to the first one.
        elevator : Wing | str | None
            The elevator of the airplane. If not specified, will default to the first of the other
            wings.
        fin : Wing | str | None
            The fin of the airplane. If not specified, will default to the second of the other
            wings. Each of these three is a wing, or the name of one of the airplane.

        Returns
        -------
        str
            The XML file contents, as a string. Also exports the airplane geometry to an
            XFLR5 `.xml` file.

            To import the `.xml` file into XFLR5, go to File -> Import -> Import from XML.
        """
        airplane = self._view()
        ### Handle default arguments
        if mass_props is None:
            from aerosandbox.weights.mass_properties import MassProperties

            mass_props = MassProperties(
                mass=1,
                x_cg=0,
                y_cg=0,
                z_cg=0,
            )

        main_wing, elevator, fin = (
            airplane.wings[_index_of_wing(airplane.wings, wing, argument)] if isinstance(wing, str) else wing
            for wing, argument in ((main_wing, "main_wing"), (elevator, "elevator"), (fin, "fin"))
        )
        ### Identify which wings are the main wing, elevator, and fin.
        wings_specified = [
            main_wing is not None,
            elevator is not None,
            fin is not None,
        ]
        if any(wings_specified):
            if sum(wings_specified) < min(3, len(airplane.wings)):
                raise ValueError(
                    "If any wings are specified (`main_wing`, `elevator`, `fin`), then all wings must be specified."
                )
        elif len(airplane.wings) > 0:
            import warnings

            warnings.warn(
                "No wings were specified (`main_wing`, `elevator`, `fin`). Automatically assigning the main wing (the "
                "first one, unless `Airplane.main_wing` names another) to `main_wing`, and the others in their order to "
                "`elevator` and `fin`. If this is not correct, manually specify these with (`main_wing`, `elevator`, "
                "and `fin`) arguments.",
                stacklevel=_user_stacklevel(),
            )
            if len(airplane.wings) > 3:
                raise ValueError(
                    "Could not automatically parse which wings should be assigned to which XFLR5 lifting surfaces, "
                    "since there are too many. Manually assign these with (`main_wing`, `elevator`, and `fin`) "
                    "arguments."
                )
            main = airplane._get_main_wing()
            wings = sorted(airplane.wings, key=lambda wing: wing is not main)
            main_wing, elevator, fin = [*wings, None, None][:3]

        ### Determine where point masses should be in order to yield the specified mass properties.
        point_masses = mass_props.generate_possible_set_of_point_masses()

        ### Handle the fuselage
        if include_fuselages:
            raise NotImplementedError(
                "Fuselage export to XFLR5 is not yet implemented."
            )

        ### Write the XML file.
        import xml.etree.ElementTree as ET

        base_xml = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE explane>
<explane version="1.0">
    <Units>
        <length_unit_to_meter>1</length_unit_to_meter>
        <mass_unit_to_kg>1</mass_unit_to_kg>
    </Units>
    <Plane>
        <Name></Name>
        <Description></Description>
        <Inertia>
        </Inertia>
        <has_body>false</has_body>
    </Plane>
</explane>
"""

        root = ET.fromstring(base_xml)
        plane = root.find("Plane")
        assert plane is not None  # In the template above
        name, inertia = plane.find("Name"), plane.find("Inertia")
        assert name is not None and inertia is not None
        name.text = self.name

        ### Add point masses
        for i, point_mass in enumerate(point_masses):
            point_mass_xml = ET.SubElement(inertia, "Point_Mass")

            for k, v in {
                "Tag": f"pm{i}",
                "Mass": point_mass.mass,
                "coordinates": ",".join([str(x) for x in point_mass.xyz_cg]),
            }.items():
                subelement = ET.SubElement(point_mass_xml, k)
                subelement.text = str(v)

        ### Add the wings
        for wing, wing_type in [
            (main_wing, "MAINWING"),
            (elevator, "ELEVATOR"),
            (fin, "FIN"),
        ]:
            if wing is None:
                continue
            wing = wing._in_file_axes("XFLR5")

            is_fin = wing_type == "FIN"
            is_double_fin = is_fin and wing.symmetric

            if not is_fin and not wing.symmetric:
                import warnings

                warnings.warn(
                    f"XFLR5 mirrors every main wing and elevator, but the wing '{wing.name}' is not symmetric.\n"
                    "In XFLR5, it will have a second half. (To export a wing that is given from tip to tip,\n"
                    "give its right half instead, with `symmetric=True`.)",
                    stacklevel=_user_stacklevel(),
                )

            # XFLR5 twists each cross-section about its quarter-chord point, so the untwisted wing that
            # it starts from has its quarter-chord points where those of this (twisted) wing are.
            # (See `Wing::createSurfaces()` and `Surface::setTwist()` in the source code of XFLR5 v6.)
            quarter_chords = wing._compute_points(0.25)
            x_offsets = [
                quarter_chord[0] - 0.25 * xsec.chord
                for quarter_chord, xsec in zip(quarter_chords, wing.xsecs)
            ]
            position = [x_offsets[0], quarter_chords[0][1], quarter_chords[0][2]]

            if is_fin:
                y_position = 0.0
            else:  # XFLR5 ignores the y-coordinate of the position of these wings
                y_position = position[1]
                position[1] = 0.0

            wingxml = ET.SubElement(plane, "wing")

            for k, v in {
                "Name": wing.name,
                "Type": wing_type,
                "Position": ",".join([str(x) for x in position]),
                "Tilt_angle": 0.0,
                "Symetric": is_fin or wing.symmetric,  # This tag is a typo in XFLR...
                "isFin": is_fin,
                "isDoubleFin": is_double_fin,
                "isSymFin": False,  # This would be a fin that is mirrored about its root
            }.items():
                subelement = ET.SubElement(wingxml, k)
                subelement.text = str(v).lower() if isinstance(v, bool) else str(v)

            sections = ET.SubElement(wingxml, "Sections")

            lengths, dihedrals = [], []
            for i in range(len(wing.xsecs) - 1):
                if wing._section_has_span(i):
                    _, dy, dz = quarter_chords[i + 1] - quarter_chords[i]
                else:  # A step; XFLR5 puts the leading edges on both sides at the same y and z
                    dy, dz = 0.0, 0.0
                lengths.append((dy**2 + dz**2) ** 0.5)
                if is_double_fin:  # Positive dihedral leans the fins inboard
                    dihedrals.append(np.arctan2d(-dy, dz))
                elif is_fin:  # Positive dihedral leans the fin to the right
                    dihedrals.append(np.arctan2d(dy, dz))
                else:
                    dihedrals.append(np.arctan2d(dz, dy))
            lengths.append(0.0)
            dihedrals.append(0.0)

            # XFLR5 twists the root about the y-axis (about the z-axis for fins), also if there is dihedral.
            # So, it needs more twist there for the same incidence of the first panel.
            twists = [xsec.twist_deg for xsec in wing.xsecs]
            i_root = next(i for i in range(len(lengths)) if wing._section_has_span(i))
            if twists[i_root] != 0 and np.abs(np.cosd(dihedrals[i_root])) < 0.1:
                raise ValueError(
                    f"XFLR5 cannot twist the root of the wing '{wing.name}', as the wing is "
                    f"{'horizontal' if is_fin else 'vertical'} there.\n"
                    "Set its twist there to 0, or choose another role for it: see the arguments `main_wing`, "
                    "`elevator`, and `fin`."
                )
            twists[i_root] = np.arctan2d(
                np.tand(twists[i_root]) / np.cosd(dihedrals[i_root]), 1
            )
            sideways = abs(twists[i_root] * np.sind(dihedrals[i_root]))
            if sideways > 1:
                import warnings

                warnings.warn(
                    f"XFLR5 cannot twist the root of the wing '{wing.name}' about its span, as the wing has\n"
                    "dihedral there. In XFLR5, the first panel has the same incidence, but the chord line of the\n"
                    f"root also points {sideways:.1f} degrees sideways.",
                    stacklevel=_user_stacklevel(),
                )

            # The upper side of a single fin is on the right in XFLR5, and on the left here
            is_single_fin = is_fin and not is_double_fin
            upside_down = sorted(
                {
                    f"{xsec.airfoil.name} (upside down)"
                    for xsec in wing.xsecs
                    if is_single_fin and abs(xsec.airfoil.max_camber()) > 1e-6
                }
            )
            if upside_down:
                import warnings

                warnings.warn(
                    f"XFLR5's single fin has the upper side of its airfoils on the right, so the fin '{wing.name}' "
                    f"has these airfoils turned over: {', '.join(upside_down)}. XFLR5 needs their .dat files, next "
                    "to the .xml file. For each, write one with `turned = airfoil.scale(1, -1)`, "
                    f'`turned.name = "{upside_down[0]}"`, and `turned.write_dat("{upside_down[0]}.dat")`.',
                    stacklevel=_user_stacklevel(),
                )

            for i, xsec in enumerate(wing.xsecs):
                sect = ET.SubElement(sections, "Section")
                foil_name = xsec.airfoil.name
                if is_single_fin and abs(xsec.airfoil.max_camber()) > 1e-6:
                    foil_name = f"{foil_name} (upside down)"

                for k, v in {
                    "y_position": y_position,
                    "Chord": xsec.chord,
                    "xOffset": x_offsets[i] - x_offsets[0],
                    "Dihedral": dihedrals[i],
                    "Twist": -twists[i] if is_single_fin else twists[i],
                    "Left_Side_FoilName": foil_name,
                    "Right_Side_FoilName": foil_name,
                    "x_number_of_panels": 8,
                    "y_number_of_panels": 8,
                }.items():
                    subelement = ET.SubElement(sect, k)
                    subelement.text = str(v)

                # XFLR5 measures y_position along the wing, not along the y-axis
                y_position = y_position + lengths[i]

        ### Indents the XML file properly
        def indent(elem, level=0):
            i = "\n" + level * "  "
            if len(elem):
                if not elem.text or not elem.text.strip():
                    elem.text = i + "  "
                if not elem.tail or not elem.tail.strip():
                    elem.tail = i
                for elem in elem:
                    indent(elem, level + 1)
                if not elem.tail or not elem.tail.strip():
                    elem.tail = i
            else:
                if level and (not elem.tail or not elem.tail.strip()):
                    elem.tail = i

        indent(root)

        xml_string = ET.tostring(root, encoding="UTF-8", xml_declaration=True).decode()

        with open(_to_write(filename), "w+") as f:
            f.write(xml_string)

        return xml_string

    def export_OpenVSP(self, filename: Path | str) -> None:
        """
        Export the airplane geometry to an OpenVSP model (`.vsp3`). OpenVSP does not need to be installed.

        Wings, fuselages, and propulsors become normal parts of OpenVSP that you can edit. Lengths are in
        meters. OpenVSP has no units, so nothing in the file says so.

        Control surfaces and the lengths of propulsors are left out, with a warning. The masses of an airplane and
        the colors of its parts are not written.

        Experimental: its names, arguments and results may change in any 5.x release.

        Parameters
        ----------
        filename : Path | str
            The filename to export to. Should include the ".vsp3" extension.

        Returns
        -------
        None
            None (writes the file to disk).
        """
        from aerosandbox.geometry.openvsp_io._vsp3 import write_vsp3

        write_vsp3(self, _to_write(filename))

    def export_OpenVSP_vspscript(
        self,
        filename: Path | str,
    ) -> str:
        """
        Export the airplane geometry to a `*.vspscript` file compatible with OpenVSP.

        Control surfaces are shown with their deflections (except for leading-edge devices). A propulsor becomes a
        propeller disk, and also a cylinder if it has a length.

        To write a model that OpenVSP opens directly, use `Airplane.export_OpenVSP()`.

        Experimental: its names, arguments and results may change in any 5.x release.

        To import the `.vspscript` file into OpenVSP:

        Open OpenVSP, then File -> Run Script -> Select the `.vspscript` file.

        Parameters
        ----------
        filename : Path | str
            The filename to export to, given as a string or Path. Should include the
            ".vspscript" extension.

        Returns
        -------
        str
            A string of the file contents, and also saves the file to the specified filename.
        """
        from aerosandbox.geometry.openvsp_io.asb_to_openvsp.airplane_vspscript_generator import (
            generate_airplane,
        )

        vspscript_code = generate_airplane(self)

        with open(_to_write(filename), "w+") as f:
            f.write(vspscript_code)

        return vspscript_code


def _style_panes(
    ax: "Axes3D", color: str | tuple[float, float, float] | None, alpha: float | None
) -> None:
    """Set the color and the alpha of the background panes of a 3D axes, where given."""
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane = cast("_Axis3D", axis).pane  # Matplotlib's stubs know `xaxis` and `yaxis` only as those of 2D axes
        if color is not None:
            pane.set_facecolor(color)
        if alpha is not None:
            pane.set_alpha(alpha)


def _divide_outlines(
    airfoils: list[Airfoil], split_leading_edge: bool
) -> list[list[np.ndarray]]:
    """
    Divide the outlines of the airfoils of a wing into edges for a CAD program.

    An airfoil with corners, such as a flat plate, has straight edges between them; `Airfoil.repanel()` has the same rule
    for what a corner is. A loft needs the same edges at all cross-sections, so the other airfoils are divided, too, at
    the same fractions of the length of the upper or lower side.

    Parameters
    ----------
    airfoils : list[Airfoil]
        The airfoils of all cross-sections.
    split_leading_edge : bool
        Whether to divide airfoils without corners at the leading edge.

    Returns
    -------
    list[list[np.ndarray]]
        For each airfoil, its edges in order, from the trailing edge over the upper side. Each is an array of points
        [x, y]. If it has two, it is straight.
    """
    import scipy.interpolate

    outlines = [np.stack([af.x(), af.y()], axis=1) for af in airfoils]
    has_corners = [
        [is_polygon for _, is_polygon in Airfoil._resample_sides(af)] for af in airfoils
    ]
    if not (split_leading_edge or np.any(has_corners)):
        return [[outline] for outline in outlines]

    edges: list[list[np.ndarray]] = [[] for _ in airfoils]
    for side in (0, 1):  # Upper and lower
        # Both have the leading-edge point, so that the outline is closed.
        curves = []
        for airfoil, outline in zip(airfoils, outlines):
            i = airfoil.LE_index()
            points = [outline[: i + 1], outline[i:]][side]
            distances = np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
            curves.append((points, np.concatenate([[0], distances]) / distances[-1]))

        corners = np.unique(
            np.concatenate(
                [[0, 1]]
                + [
                    f
                    for (_, f), is_polygon in zip(curves, has_corners)
                    if is_polygon[side]
                ]
            )
        )
        corners = corners[np.diff(corners, append=2) > 1e-6]  # Without duplicates

        for i, (points, fractions) in enumerate(curves):
            # (Untraced by `torch.compile()`: SciPy reads an airfoil's points, which are read-only, see `_in_aerosandbox()`)
            if has_corners[i][side]:
                curve = untraced(scipy.interpolate.make_interp_spline, fractions, points, k=1)
                fractions = np.array([])
            else:
                curve = untraced(scipy.interpolate.CubicSpline, fractions, points)
            for a, b in itertools.pairwise(corners):
                inside = fractions[(fractions > a + 1e-6) & (fractions < b - 1e-6)]
                edges[i].append(curve(np.concatenate([[a], inside, [b]])))
    return edges


def _has_blades(propulsor: Propulsor) -> "TypeGuard[Propeller]":
    """Whether a propulsor is drawn by its blades: an `asb.Propeller`."""
    from aerosandbox.propulsion.propeller import Propeller

    return isinstance(propulsor, Propeller)


def _mesh_propulsor(propulsor: Propulsor) -> tuple[np.ndarray, np.ndarray]:
    """
    Mesh a propulsor with quadrilaterals: a propeller by its blades (`Propeller.mesh_body()`); else as a flat disk, or
    as a closed cylinder if it has a length.

    Returns a (points, faces) tuple in standard mesh format; see `mesh_utilities`.
    """
    if _has_blades(propulsor):
        return propulsor.mesh_body()
    n = 60
    theta = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    ends = [0] if propulsor.length == 0 else [0, 1]
    points = np.concatenate(
        [np.stack(propulsor.get_disk_3D_coordinates(theta, l), axis=1) for l in ends]
    )
    # Each end face is divided into parallel strips
    faces = [
        [n * end + i, n * end + i + 1, n * end + n - 2 - i, n * end + n - 1 - i]
        for end in ends
        for i in range(n // 2 - 1)
    ]
    if len(ends) == 2:
        # Turn the first end face around, so that all faces point outward
        faces = [f[::-1] for f in faces[: n // 2 - 1]] + faces[n // 2 - 1 :]
        faces += [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    return points, np.array(faces)


def _edges(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The edges of a mesh of triangles between faces that are not in one plane, as lines with NaN between them."""
    points = np.asarray(points, dtype=float)
    a, b, c = (points[faces[:, k]] for k in range(3))
    normals = np.cross(b - a, c - a)
    normals = normals / np.maximum(
        np.linalg.norm(normals, axis=1, keepdims=True), 1e-300
    )
    edges = {}
    for f, face in enumerate(faces):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            edges.setdefault(tuple(sorted((int(face[i]), int(face[j])))), []).append(f)
    lines = [
        [points[i], points[j], [np.nan] * 3]
        for (i, j), sides in edges.items()
        if len(sides) != 2 or normals[sides[0]] @ normals[sides[1]] < 1 - 1e-9
    ]
    return np.concatenate(lines, axis=0) if lines else np.zeros((0, 3))


def _editable(parts) -> list:
    """The parts as a list, with copies of those that are read-only (placed), so that the airplane can change them."""
    return [part.copy() if _is_read_only(part) else part for part in parts]


def _control_surfaces_of(parts) -> list:
    """The control surfaces of the wings among these parts and their children, in the order of the tree of parts."""
    return [
        surface
        for part in _walk(parts)
        if isinstance(part, Wing)
        for xsec in part.xsecs
        for surface in xsec.control_surfaces
    ]


if __name__ == "__main__":
    import aerosandbox as asb

    # import aerosandbox.numpy as np
    import aerosandbox.tools.units as u

    def ft(feet, inches=0):  # Converts feet (and inches) to meters
        return feet * u.foot + inches * u.inch

    naca2412 = asb.Airfoil("naca2412")
    naca0012 = asb.Airfoil("naca0012")

    airplane = Airplane(
        name="Cessna 152",
        wings=[
            asb.Wing(
                name="Wing",
                xsecs=[
                    asb.WingXSec(xyz_le=[0, 0, 0], chord=ft(5, 4), airfoil=naca2412),
                    asb.WingXSec(
                        xyz_le=[0, ft(7), ft(7) * np.sind(1)],
                        chord=ft(5, 4),
                        airfoil=naca2412,
                        control_surfaces=[
                            asb.ControlSurface(
                                name="aileron",
                                symmetric=False,
                                hinge_point=0.8,
                                deflection_deg=0,
                            )
                        ],
                    ),
                    asb.WingXSec(
                        xyz_le=[
                            ft(4, 3 / 4) - ft(3, 8 + 1 / 2),
                            ft(33, 4) / 2,
                            ft(33, 4) / 2 * np.sind(1),
                        ],
                        chord=ft(3, 8 + 1 / 2),
                        airfoil=naca0012,
                    ),
                ],
                symmetric=True,
            ),
            asb.Wing(
                name="Horizontal Stabilizer",
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, 0, 0],
                        chord=ft(3, 8),
                        airfoil=naca0012,
                        twist_deg=-2,
                        control_surfaces=[
                            asb.ControlSurface(
                                name="elevator",
                                symmetric=True,
                                hinge_point=0.75,
                                deflection_deg=0,
                            )
                        ],
                    ),
                    asb.WingXSec(
                        xyz_le=[ft(1), ft(10) / 2, 0],
                        chord=ft(2, 4 + 3 / 8),
                        airfoil=naca0012,
                        twist_deg=-2,
                    ),
                ],
                symmetric=True,
            ).translate([ft(13, 3), 0, ft(-2)]),
            asb.Wing(
                name="Vertical Stabilizer",
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[ft(-5), 0, 0],
                        chord=ft(8, 8),
                        airfoil=naca0012,
                    ),
                    asb.WingXSec(
                        xyz_le=[ft(0), 0, ft(1)],
                        chord=ft(3, 8),
                        airfoil=naca0012,
                        control_surfaces=[
                            asb.ControlSurface(
                                name="rudder", hinge_point=0.75, deflection_deg=0
                            )
                        ],
                    ),
                    asb.WingXSec(
                        xyz_le=[ft(0, 8), 0, ft(5)],
                        chord=ft(2, 8),
                        airfoil=naca0012,
                    ),
                ],
            ).translate([ft(16, 11) - ft(3, 8), 0, ft(-2)]),
        ],
        fuselages=[
            asb.Fuselage(
                xsecs=[
                    asb.FuselageXSec(
                        xyz_c=[0, 0, ft(-1)],
                        radius=0,
                    ),
                    asb.FuselageXSec(
                        xyz_c=[0, 0, ft(-1)],
                        radius=ft(1.5),
                        shape=3,
                    ),
                    asb.FuselageXSec(
                        xyz_c=[ft(3), 0, ft(-0.85)],
                        radius=ft(1.7),
                        shape=7,
                    ),
                    asb.FuselageXSec(
                        xyz_c=[ft(5), 0, ft(0)],
                        radius=ft(2.7),
                        shape=7,
                    ),
                    asb.FuselageXSec(
                        xyz_c=[ft(10, 4), 0, ft(0.3)],
                        radius=ft(2.3),
                        shape=7,
                    ),
                    asb.FuselageXSec(
                        xyz_c=[ft(21, 11), 0, ft(0.8)],
                        radius=ft(0.3),
                        shape=3,
                    ),
                ]
            ).translate([ft(-5), 0, ft(-3)])
        ],
    )

    airplane.draw_three_view()
    # airplane.export_XFLR5_xml("test.xml", mass_props=asb.MassProperties(mass=1, Ixx=1, Iyy=1, Izz=1))


def _index_of_wing(
    wings: Sequence[Wing], wing: "Wing | str", argument: str = "wing", index: bool = False
) -> int:
    """
    The index in `wings`, those of an airplane (placed, or in its tree as given), of a wing chosen by itself (or a copy
    of it that the airplane placed, as in `airplane.wings`) or by its name: the one rule wherever a wing is chosen. An
    error names `argument` and lists the names of the wings, and, for a caller that also takes an index (`index`), says
    so.
    """
    ways = "by itself, by its name, or by its index in `airplane.wings`" if index else "by itself or by its name"
    if isinstance(wing, str):
        found, what = [i for i, w in enumerate(wings) if w.name == wing], f"named {wing!r}"
    elif isinstance(wing, Wing):
        found, what = [i for i, w in enumerate(wings) if _source(w) is _source(wing)], "this one"
    else:
        raise TypeError(f"`{argument}` is a `Wing`, or the name of one, not of type `{type(wing).__name__}`.")
    if len(found) != 1:
        raise ValueError(
            f"`{argument}` must be one wing of the airplane, given {ways}, but {len(found)} of its "
            f"wings are {what}. The names of its wings are: {[w.name for w in wings]}."
        )
    return found[0]
