import itertools
from aerosandbox._optional_packages import optional_package
from aerosandbox import AeroSandboxObject, _version5
from aerosandbox.common import _PartsList
from aerosandbox._renamed import renamed_arguments
from typing import Any, Literal, Mapping, Sequence, TYPE_CHECKING
import aerosandbox.numpy as np
import aerosandbox.geometry.mesh_utilities as mesh_utils
from aerosandbox.geometry.airfoil import Airfoil
from aerosandbox.geometry.wing import Wing, _warned_upside_down
from aerosandbox.geometry.fuselage import Fuselage
from aerosandbox.geometry.propulsor import Propulsor
from aerosandbox.numpy.typing import Scalar
from aerosandbox.weights.mass_properties import MassProperties
import copy
from pathlib import Path

if TYPE_CHECKING:
    import matplotlib.axes
    from cadquery import Workplane

# The attributes of an airplane that are lists of parts, which warn as `_PartsList` does
_PARTS = ("wings", "fuselages", "propulsors")


class Airplane(AeroSandboxObject):
    """
    An airplane, made of wings, fuselages and propulsors.

    An Airplane consists chiefly of a collection of wings and fuselages. These can be
    accessed with `Airplane.wings` and `Airplane.fuselages`, which gives a list of those
    respective components. Each wing is a Wing object, and each fuselage is a Fuselage
    object.
    """

    def __init__(
        self,
        name: str | None = None,
        xyz_ref: np.ndarray | Sequence[float] | None = None,
        wings: Sequence[Wing] | None = None,
        fuselages: Sequence[Fuselage] | None = None,
        propulsors: Sequence[Propulsor] | None = None,
        s_ref: float | None = None,
        c_ref: float | None = None,
        b_ref: float | None = None,
        analysis_specific_options: dict[type, dict[str, Any]] | None = None,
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

            (In a future version, this will be deprecated and replaced with `asb.MassProperties`.)
        wings : Sequence[Wing] | None
            A list of Wing objects that are a part of the airplane.
        fuselages : Sequence[Fuselage] | None
            A list of Fuselage objects that are a part of the airplane.
        propulsors : Sequence[Propulsor] | None
            A list of Propulsor objects that are a part of the airplane.
        s_ref : float | None
            Reference area. If undefined, it's set from the area of the first Wing object.
            (Note: will be deprecated.)
        c_ref : float | None
            Reference chord. If undefined, it's set from the mean aerodynamic chord of the
            first Wing object. (Note: will be deprecated.)
        b_ref : float | None
            Reference span. If undefined, it's set from the span of the first Wing object.
            (Note: will be deprecated.)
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
            >>>         profile_drag_coefficient=0.01,
            >>>     )
            >>> }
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

        ### Initialize
        self.name = name
        self.xyz_ref = np.array(xyz_ref)
        self.wings = wings
        self.fuselages = fuselages
        self.propulsors = propulsors
        self.analysis_specific_options = analysis_specific_options

        ### Assign reference values. Those from the geometry are kept, to tell if it changes later (see
        # `_warn_if_references_changed()`).
        for key, value in (("s_ref", s_ref), ("c_ref", c_ref), ("b_ref", b_ref)):
            setattr(
                self,
                key,
                self._reference_from_geometry(key) if value is None else value,
            )
        self._references_from_geometry = {
            key: getattr(self, key)
            for key, value in (("s_ref", s_ref), ("c_ref", c_ref), ("b_ref", b_ref))
            if value is None
        }
        self._geometry_of_references = self._get_geometry_of_references()

    # For airplanes of before 4.6, and the reference values that the user set
    _references_from_geometry: dict[str, Any] = {}
    _geometry_of_references: tuple | None = None

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._references_from_geometry:  # Set by the user, from now on
            self._references_from_geometry = {
                k: v for k, v in self._references_from_geometry.items() if k != name
            }
        if name in _PARTS and type(value) in (list, _PartsList):  # A copy, as in 5.0
            value = _PartsList(value)
        super().__setattr__(name, value)

    def __setstate__(self, state: dict | tuple) -> None:
        """Restore an airplane from a pickle, a copy, or a file, whose lists of parts are plain lists."""
        super().__setstate__(state)
        for name in _PARTS:
            if type(vars(self).get(name)) is list:
                self.__dict__[name] = _PartsList(self.__dict__[name])

    def _reference_from_geometry(self, key: str) -> Any:
        """Compute `s_ref`, `c_ref`, or `b_ref` from the first wing, or else from the first fuselage."""
        if len(self.wings) > 0:
            wing = self.wings[0]
            return {
                "s_ref": wing.area,
                "c_ref": wing.mean_aerodynamic_chord,
                "b_ref": lambda: wing.span(include_centerline_distance=True),
            }[key]()
        if len(self.fuselages) > 0:
            fuselage = self.fuselages[0]
            return {
                "s_ref": fuselage.area_projected,
                "c_ref": fuselage.length,
                "b_ref": lambda: fuselage.area_projected() / fuselage.length(),
            }[key]()
        raise ValueError(
            f"`{key}` was not provided, and a value cannot be inferred automatically from wings or fuselages.\n"
            "You must set this manually when instantiating your asb.Airplane object."
        )

    def _get_geometry_of_references(self) -> tuple:
        """
        Return what the reference values of the geometry depend on: the data of the first wing (or else fuselage) and
        of its cross-sections, with other objects by their identity. This is faster to compare than to compute them.
        """
        parts = self.wings if len(self.wings) > 0 else self.fuselages
        if len(parts) == 0:
            return ()

        def get_data(x):
            if type(x) is np.ndarray and x.dtype.kind in "biuf":
                return x.shape, x.dtype.str, x.tobytes()
            if x is None or isinstance(x, (bool, int, float, str)):
                return x
            return id(x)

        part = parts[0]
        return (
            id(part),
            tuple(map(get_data, vars(part).values())),
            tuple(tuple(map(get_data, vars(xsec).values())) for xsec in part.xsecs),
        )

    def _warn_if_references_changed(self) -> None:
        """
        Warn if `s_ref`, `c_ref`, or `b_ref` came from the geometry, which has changed since: in AeroSandbox 5.0, they
        follow it, unless they are set. (Values set later, also by `airplane.s_ref = ...`, don't warn.)
        """
        if not self._references_from_geometry:
            return
        geometry = self._get_geometry_of_references()
        if geometry == self._geometry_of_references:
            return
        changed = []
        for key, value in self._references_from_geometry.items():
            if np.is_symbolic(value):
                continue  # Can't tell
            try:
                now = self._reference_from_geometry(key)
            except ValueError:  # Such as a wing without a span
                continue
            if np.is_symbolic(now) or not np.array_equal(now, value):
                changed.append(key)
        if not changed:  # Such as a copy, or a wing that moved
            self._geometry_of_references = geometry
            return
        they = "they follow" if len(changed) > 1 else "it follows"
        _version5.warn(
            f"The airplane's {', '.join(f'`{key}`' for key in changed)} came from its geometry when it was made, "
            f"which has changed since. In AeroSandbox 5.0, {they} the geometry, which changes the coefficients. For "
            f"the same results in both versions, set the values that you want, as in "
            f"`Airplane(..., {', '.join(f'{key}=...' for key in changed)})` or `airplane.{changed[0]} = ...`, or make "
            f"the airplane after changing its wings."
        )

    def _warn_of_upside_down_wings(self) -> None:
        """Warn of each wing that is upside down here, but not in AeroSandbox 5.0, see `Wing._warn_if_upside_down()`."""
        for wing in self.wings:
            wing._warn_if_upside_down()

    def _with_fixed_references(self) -> "Airplane":
        """Return a copy whose reference values no longer follow the geometry in AeroSandbox 5.0, such as to deform it."""
        self._warn_if_references_changed()
        airplane = self.copy()
        airplane._references_from_geometry = {}
        return airplane

    def __repr__(self):
        n_wings = len(self.wings)
        n_fuselages = len(self.fuselages)
        return (
            f"Airplane '{self.name}' "
            f"({n_wings} {'wing' if n_wings == 1 else 'wings'}, "
            f"{n_fuselages} {'fuselage' if n_fuselages == 1 else 'fuselages'})"
        )

    # TODO def add_wing(wing: 'Wing') -> None

    def _with_deflected_shape(self) -> "Airplane":
        """
        Return this airplane with its control surface deflections as a part of its shape.

        For drawings and exports only; see `Wing._with_deflected_shape()`.
        """
        airplane = self.copy()
        airplane.wings = [
            new_wing for wing in self.wings for new_wing in wing._with_deflected_shape()
        ]
        return airplane

    def mesh_body(
        self,
        method="quad",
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
        if thin_wings:
            wing_meshes = [
                wing.mesh_thin_surface(
                    method=method,
                )
                for wing in self.wings
            ]
        else:
            wing_meshes = [
                wing.mesh_body(
                    method=method,
                )
                for wing in self.wings
            ]

        fuse_meshes = [fuse.mesh_body(method=method) for fuse in self.fuselages]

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

        def get_color(component, default: str | None = None):
            # (Objects from old files may not have this attribute.)
            color = getattr(component, "color", None)
            return default if color is None else color

        if backend == "matplotlib":
            import matplotlib.pyplot as plt
            import aerosandbox.tools.pretty_plots as p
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

            ### Set the background pane color
            if set_background_pane_color is not None:
                ax.xaxis.pane.set_facecolor(set_background_pane_color)
                ax.yaxis.pane.set_facecolor(set_background_pane_color)
                ax.zaxis.pane.set_facecolor(set_background_pane_color)

            ### Set the background pane alpha
            if set_background_pane_alpha is not None:
                ax.xaxis.pane.set_alpha(set_background_pane_alpha)
                ax.yaxis.pane.set_alpha(set_background_pane_alpha)
                ax.zaxis.pane.set_alpha(set_background_pane_alpha)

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

            for prop in airplane.propulsors:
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

        points, faces = mesh_utils.stack_meshes(*meshes, *propulsor_meshes)

        ### The color of each face (red, green, blue, and alpha, from 0 to 255), if any component has one
        components = [*airplane.wings, *airplane.fuselages, *airplane.propulsors]
        face_colors = None
        if any(get_color(component) is not None for component in components):
            from matplotlib.colors import to_rgba

            face_colors = np.repeat(
                [
                    to_rgba(get_color(component, "lightgray"))
                    for component in components
                ],
                [len(mesh[1]) for mesh in (*meshes, *propulsor_meshes)],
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
    ) -> "matplotlib.axes.Axes":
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
        "matplotlib.axes.Axes"
            The Matplotlib axis that was drawn on.
        """
        ### Set defaults
        if fuselage_longeron_theta is None:
            fuselage_longeron_theta = np.linspace(0, 2 * np.pi, 8 + 1)[:-1]

        import matplotlib.pyplot as plt
        import aerosandbox.tools.pretty_plots as p

        if ax is None:
            _, ax = p.figure3d(figsize=(8, 8), computed_zorder=False)

        else:
            if not p.ax_is_3d(ax):
                raise ValueError("`ax` must be a 3D axis.")

        plt.sca(ax)

        ### Set the view angle
        if use_preset_view_angle is not None:
            p.set_preset_3d_view_angle(use_preset_view_angle)

        ### Set the background pane color
        if set_background_pane_color is not None:
            ax.xaxis.pane.set_facecolor(set_background_pane_color)
            ax.yaxis.pane.set_facecolor(set_background_pane_color)
            ax.zaxis.pane.set_facecolor(set_background_pane_color)

        ### Set the background pane alpha
        if set_background_pane_alpha is not None:
            ax.xaxis.pane.set_alpha(set_background_pane_alpha)
            ax.yaxis.pane.set_alpha(set_background_pane_alpha)
            ax.zaxis.pane.set_alpha(set_background_pane_alpha)

        def plot_line(
            xyz: np.ndarray,
            symmetric: bool = False,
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

        def reshape(x):
            return np.reshape(np.array(x), (1, 3))

        airplane = self._with_deflected_shape()

        ##### Wings
        for wing in airplane.wings:
            try:
                if wing.color is not None:
                    color_to_use = wing.color
                else:
                    color_to_use = color
            except AttributeError:
                color_to_use = color

            ### LE and TE lines
            for xy in [
                (0, 0),  # Leading Edge
                (1, 0),  # Trailing Edge
            ]:
                plot_line(
                    np.stack(wing.mesh_line(x_nondim=xy[0], z_nondim=xy[1]), axis=0),
                    symmetric=wing.symmetric,
                    linewidth=thick_linewidth,
                    color=color_to_use,
                )

            ### Top and Bottom lines
            x = 0.4
            afs = [xsec.airfoil for xsec in wing.xsecs]
            thicknesses = np.array([af.local_thickness(x_over_c=x) for af in afs])

            plot_line(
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
            plot_line(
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
            for i, xsec in enumerate(wing.xsecs):
                xg_local, yg_local, zg_local = wing._compute_frame_of_WingXSec(i)
                xg_local = reshape(xg_local)
                yg_local = reshape(yg_local)
                zg_local = reshape(zg_local)
                origin = reshape(xsec.xyz_le)
                scale = xsec.chord

                line_upper = (
                    origin
                    + (
                        xsec.airfoil.upper_coordinates()[:, 0].reshape((-1, 1))
                        * scale
                        * xg_local
                    )
                    + (
                        xsec.airfoil.upper_coordinates()[:, 1].reshape((-1, 1))
                        * scale
                        * zg_local
                    )
                )
                line_lower = (
                    origin
                    + (
                        xsec.airfoil.lower_coordinates()[:, 0].reshape((-1, 1))
                        * scale
                        * xg_local
                    )
                    + (
                        xsec.airfoil.lower_coordinates()[:, 1].reshape((-1, 1))
                        * scale
                        * zg_local
                    )
                )

                for line in [line_upper, line_lower]:
                    plot_line(
                        line,
                        symmetric=wing.symmetric,
                        linewidth=(
                            thick_linewidth
                            if i == 0 or i == len(wing.xsecs) - 1
                            else thin_linewidth
                        ),
                        color=color_to_use,
                    )

        ##### Fuselages
        for fuse in self.fuselages:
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
        for prop in self.propulsors:
            try:
                if prop.color is not None:
                    color_to_use = prop.color
                else:
                    color_to_use = color
            except AttributeError:
                color_to_use = color

            ### Disk
            if prop.length == 0:
                plot_line(
                    np.stack(prop.get_disk_3D_coordinates(), axis=1), color=color_to_use
                )
            ### Cylinder
            else:
                for l in [0, 1]:
                    theta = np.linspace(0, 2 * np.pi, 60 + 1)
                    plot_line(
                        np.stack(prop.get_disk_3D_coordinates(theta, l), axis=1),
                        color=color_to_use,
                    )
                for theta in np.linspace(0, 2 * np.pi, 8 + 1)[:-1]:
                    plot_line(
                        np.stack(
                            prop.get_disk_3D_coordinates(theta, np.array([0, 1])),
                            axis=1,
                        ),
                        linewidth=thin_linewidth,
                        color=color_to_use,
                    )

        if set_lims:
            points, _ = mesh_utils.stack_meshes(
                *airplane.mesh_body(stack_meshes=False),
                *[_mesh_propulsor(prop) for prop in self.propulsors],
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

    def draw_three_view(
        self,
        axs=None,
        style: Literal["shaded", "wireframe"] = "shaded",
        show: bool = True,
    ) -> np.ndarray:
        """
        Draw a standard 4-panel three-view diagram of the airplane using Matplotlib backend.

        Creates a new figure.

        Control surfaces are shown with their deflections (except for leading-edge devices).

        Parameters
        ----------
        axs
            A 2D numpy array of Matplotlib axes objects, with shape at least (2, 2). Each
            subplot must be 3D. If None, creates a new figure with the required axes.
        style : Literal["shaded", "wireframe"]
            Determines what drawing style to use for the three-view. A string, one of:

            * "shaded"
            * "wireframe"
        show : bool
            A Boolean of whether to show the figure after creating it, or to hold it so that
            the user can modify the figure further before showing.

        Returns
        -------
        np.ndarray
            A 2D NumPy array of Matplotlib axes objects, with shape (2, 2). The axes are
            arranged as follows:

            * axs[0, 0]: Top view
            * axs[0, 1]: Front view
            * axs[1, 0]: Side view
            * axs[1, 1]: Isometric view
        """
        import matplotlib.pyplot as plt
        import aerosandbox.tools.pretty_plots as p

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
        for wing in self.wings:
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
        wing_areas = [wing.area(type="projected") for wing in self.wings]
        ACs = [wing.aerodynamic_center(chord_fraction) for wing in self.wings]

        wing_AC_area_products = [AC * area for AC, area in zip(ACs, wing_areas)]

        aerodynamic_center = sum(wing_AC_area_products) / sum(wing_areas)

        return aerodynamic_center

    def mass_properties(
        self,
        density: Scalar = 0.0,
        areal_density: Scalar = 0.0,
        linear_density: Scalar = 0.0,
    ) -> MassProperties:
        """
        Compute the mass, center of gravity, and inertia of an airplane made of one material.

        This is the sum of `mass_properties()` of all wings and fuselages, with the same densities
        for each. Where they overlap (e.g., a wing that passes through a fuselage), both count.
        Propulsors are not included. If the parts have different densities, add them up instead,
        as in the example.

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
        components = [*self.wings, *self.fuselages]
        if not components:
            raise ValueError(
                f"Airplane '{self.name}' has no wings or fuselages to compute the mass of."
            )
        return sum(
            component.mass_properties(
                density=density,
                areal_density=areal_density,
                linear_density=linear_density,
            )
            for component in components
        )

    @renamed_arguments
    def with_control_deflections(
        self, *, deflections_deg: dict[str, float]
    ) -> "Airplane":
        """
        Return a copy of the airplane with the specified control surface deflections applied.

        Parameters
        ----------
        deflections_deg : dict[str, float]
            A dictionary mapping control surface names to deflections.

            * Keys: Control surface names. A name that no control surface has gives a warning.

            * Values: Deflections, in degrees. Downwards-positive, following typical
              convention.

        Returns
        -------
        Airplane
            A copy of the airplane with the specified control surface deflections applied.
        """
        names = [
            name for wing in self.wings for name in wing.get_control_surface_names()
        ]
        unknown = [name for name in deflections_deg if name not in names]
        if unknown:
            import warnings

            warnings.warn(
                f"The airplane '{self.name}' has no control surface with the name "
                f"{', '.join(repr(n) for n in unknown)}, so these deflections do nothing. "
                f"It has: {', '.join(repr(n) for n in dict.fromkeys(names)) or 'none'}.",
                stacklevel=3,  # Past `renamed_arguments`
            )

        deflected_airplane = copy.deepcopy(self)
        for wing, deflected in zip(self.wings, deflected_airplane.wings):
            if _warned_upside_down.get(id(wing)) is wing:  # The same wing, so it has warned
                _warned_upside_down[id(deflected)] = deflected

        for name, deflection in deflections_deg.items():
            for wi, wing in enumerate(deflected_airplane.wings):
                for xi, xsec in enumerate(wing.xsecs):
                    for csi, surf in enumerate(xsec.control_surfaces):
                        if surf.name == name:
                            surf.deflection_deg = deflection

        return deflected_airplane

    def generate_cadquery_geometry(
        self,
        minimum_airfoil_TE_thickness: float = 0.001,
        fuselage_tol: float = 1e-4,
        split_leading_edge: bool = True,
    ) -> "Workplane":
        """
        Use the CADQuery library (OpenCASCADE backend) to generate a 3D CAD model of the airplane.

        Each wing (or each half of a symmetric wing) and each fuselage becomes a solid. (A wing
        with a step, e.g., in chord or at the end of a deflected control surface, becomes one
        part with several solids that touch each other.) Each propulsor becomes a solid
        cylinder, or a circular face if its length is 0. All dimensions are in millimeters, the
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
            this value, to avoid degenerate (point-like) cross-sections.
        split_leading_edge : bool
            Whether to split each airfoil's outline at the leading edge into separate upper
            and lower splines. If False, the solids have the right shape, but the volume and
            mass properties that OpenCASCADE computes for wings can be far too low (by up to
            about 40%, depending on the airfoil).

        Returns
        -------
        "Workplane"
            A CADQuery Assembly object containing the CAD parts of the airplane as named
            parts.
        """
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

        # Default STEP units are mm. The scaling is done before any curve is built, as
        # OpenCASCADE's tolerances are absolute (1e-7), so it is more robust on larger numbers.
        def spline(points):
            return cq.Edge.makeSpline(
                [cq.Vector(*(1000 * float(x) for x in xyz)) for xyz in points]
            )

        for wing in self._with_deflected_shape().wings:
            xsec_wires = []
            airfoils = []

            for xsec in wing.xsecs:
                af = xsec.airfoil
                # Called via the class, as `KulfanAirfoil.TE_thickness` is a number, not a method.
                if Airfoil.TE_thickness(af) < minimum_airfoil_TE_thickness:
                    af = af.set_TE_thickness(thickness=minimum_airfoil_TE_thickness)
                airfoils.append(af)

            for i, (xsec, outline) in enumerate(
                zip(wing.xsecs, _divide_outlines(airfoils, split_leading_edge))
            ):
                xg_local, _, zg_local = wing._compute_frame_of_WingXSec(i)

                # Pointed tips are enlarged to a tiny chord, to avoid a degenerate face there.
                # (The chord is negative if a deflected trailing edge is ahead of the nose.)
                chord = xsec.chord if np.abs(xsec.chord) > 1e-4 else 1e-4
                parts = [
                    xsec.xyz_le + chord * part @ np.stack([xg_local, zg_local], axis=0)
                    for part in outline
                ]
                edges = [spline(part) for part in parts]

                if not np.allclose(parts[0][0], parts[-1][-1], rtol=0, atol=1e-9):
                    edges.append(
                        cq.Edge.makeLine(edges[-1].endPoint(), edges[0].startPoint())
                    )

                xsec_wires.append(cq.Wire.assembleEdges(edges))

            # Where the wing has a step (e.g., in chord, or at the end of a deflected control
            # surface), it is divided into solids that touch each other. (Fusing them into one is not
            # robust, as their end faces almost coincide.)
            groups = [[xsec_wires[0]]]
            for i, wire in enumerate(xsec_wires[1:]):
                if wing._section_has_span(i):
                    groups[-1].append(wire)
                else:
                    groups.append([wire])
            solids = [
                cq.Solid.makeLoft(group, ruled=True).clean()
                for group in groups
                if len(group) > 1
            ]
            part = solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)

            # DRY cleanup: set Wing.DEFAULT_NAME to "Untitled"
            name = "wing" if wing.name == "Untitled" else wing.name
            add_to_assembly(part, name)
            if wing.symmetric:
                add_to_assembly(part.mirror("XZ"), name)

        for fuse in self.fuselages:
            xsec_wires = []

            # Where superellipses can have corners [deg]: a diamond (`shape=1`) on the axes, and a box on the diagonals.
            # A loft needs the same edges at all cross-sections.
            shapes = [xsec.shape for xsec in fuse.xsecs]
            corners = []
            if min(shapes) < 2:
                corners += [0, 90, 180, 270]
            if max(shapes) > 2:
                corners += [45, 135, 225, 315]
            corners = sorted(corners) or [90]
            corners.append(corners[0] + 360)

            for xsec, (_, yg, zg) in zip(fuse.xsecs, fuse._compute_frames()):
                if (
                    xsec.height < fuselage_tol or xsec.width < fuselage_tol
                ):  # If the xsec is so small as to effectively be a point
                    xsec = copy.deepcopy(
                        xsec
                    )  # Modify the xsec to be big enough to not error out.
                    xsec.height = np.maximum(xsec.height, fuselage_tol)
                    xsec.width = np.maximum(xsec.width, fuselage_tol)

                # The points are 2 degrees apart, seen from the center. (With equal steps of the `theta` in
                # `get_3D_coordinates()`, almost all would be at the corners of a box.)
                edges = []
                for a, b in itertools.pairwise(corners):
                    angles = np.linspace(a, b, (b - a) // 2 + 1)
                    yz = np.stack([np.cosd(angles), np.sind(angles)], axis=1)
                    yz = yz / np.max(np.abs(yz), axis=1, keepdims=True)
                    radius = np.sum(np.abs(yz) ** xsec.shape, axis=1) ** (
                        -1 / xsec.shape
                    )
                    yz = yz * radius[:, None] * np.array([xsec.width, xsec.height]) / 2
                    edges.append(spline(xsec.xyz_c + yz @ np.stack([yg, zg], axis=0)))

                xsec_wires.append(cq.Wire.assembleEdges(edges))

            add_to_assembly(
                cq.Solid.makeLoft(xsec_wires, ruled=True).clean(),
                "fuselage" if fuse.name == "Untitled" else fuse.name,
            )

        for prop in self.propulsors:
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
        assembly.export(str(filename))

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
              AeroSandbox wrote). Set it with `airplane.with_control_deflections(deflections_deg={"elevator": -3})`.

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

    def export_AVL(self, filename, include_fuselages: bool = True):
        """
        Export this airplane's geometry to an AVL input file.

        Control surfaces become AVL's control variables, in degrees. All with the same name are one control, such as a flap
        that spans several sections. AVL files can't contain deflections, so set them in AVL: in the menu OPER, `d1 d1 10`
        deflects the first control by 10 degrees. (`from_AVL()` reads those of AeroSandbox from a comment.)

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
            airplane = self.copy()
            airplane.fuselages = []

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
            "This function will be removed in a future version of AeroSandbox.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.export_XFLR5_xml(*args, **kwargs)

    def export_XFLR5_xml(
        self,
        filename: Path | str,
        mass_props: MassProperties | None = None,
        include_fuselages: bool = False,
        mainwing: Wing | None = None,
        elevator: Wing | None = None,
        fin: Wing | None = None,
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
        mainwing : Wing | None
            The main wing of the airplane. If not specified, will default to the first wing in
            the airplane.
        elevator : Wing | None
            The elevator of the airplane. If not specified, will default to the second wing in
            the airplane.
        fin : Wing | None
            The fin of the airplane. If not specified, will default to the third wing in the
            airplane.

        Returns
        -------
        str
            The XML file contents, as a string. Also exports the airplane geometry to an
            XFLR5 `.xml` file.

            To import the `.xml` file into XFLR5, go to File -> Import -> Import from XML.
        """
        ### Handle default arguments
        if mass_props is None:
            mass_props = MassProperties(
                mass=1,
                x_cg=0,
                y_cg=0,
                z_cg=0,
            )

        ### Identify which wings are the main wing, elevator, and fin.
        wings_specified = [
            mainwing is not None,
            elevator is not None,
            fin is not None,
        ]
        if any(wings_specified):
            if sum(wings_specified) < min(3, len(self.wings)):
                raise ValueError(
                    "If any wings are specified (`mainwing`, `elevator`, `fin`), then all wings must be specified."
                )
        else:
            n_wings = len(self.wings)

            if n_wings == 0:
                pass
            else:
                import warnings

                warnings.warn(
                    "No wings were specified (`mainwing`, `elevator`, `fin`). Automatically assigning the first wing "
                    "to `mainwing`, the second wing to `elevator`, and the third wing to `fin`. If this is not "
                    "correct, manually specify these with (`mainwing`, `elevator`, and `fin`) arguments."
                )

                if n_wings == 1:
                    mainwing = self.wings[0]
                elif n_wings == 2:
                    mainwing = self.wings[0]
                    elevator = self.wings[1]
                elif n_wings == 3:
                    mainwing = self.wings[0]
                    elevator = self.wings[1]
                    fin = self.wings[2]
                else:
                    raise ValueError(
                        "Could not automatically parse which wings should be assigned to which XFLR5 lifting surfaces, "
                        "since there are too many. Manually assign these with (`mainwing`, `elevator`, and `fin`) "
                        "arguments."
                    )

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
        plane.find("Name").text = self.name

        ### Add point masses
        inertia = plane.find("Inertia")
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
            (mainwing, "MAINWING"),
            (elevator, "ELEVATOR"),
            (fin, "FIN"),
        ]:
            if wing is None:
                continue

            is_fin = wing_type == "FIN"
            is_double_fin = is_fin and wing.symmetric

            if not is_fin and not wing.symmetric:
                import warnings

                warnings.warn(
                    f"XFLR5 mirrors every main wing and elevator, but the wing '{wing.name}' is not symmetric.\n"
                    "In XFLR5, it will have a second half. (To export a wing that is given from tip to tip,\n"
                    "give its right half instead, with `symmetric=True`.)",
                    stacklevel=2,
                )

            # XFLR5 twists each cross-section about its quarter-chord point, so the untwisted wing that
            # it starts from has its quarter-chord points where those of this (twisted) wing are.
            # (See `Wing::createSurfaces()` and `Surface::setTwist()` in the source code of XFLR5 v6.)
            quarter_chords = [
                wing._compute_xyz_of_WingXSec(index=i, x_nondim=0.25, z_nondim=0)
                for i in range(len(wing.xsecs))
            ]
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
                    "Set its twist there to 0, or choose another role for it: see the arguments `mainwing`, "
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
                    stacklevel=2,
                )

            for i, xsec in enumerate(wing.xsecs):
                sect = ET.SubElement(sections, "Section")

                for k, v in {
                    "y_position": y_position,
                    "Chord": xsec.chord,
                    "xOffset": x_offsets[i] - x_offsets[0],
                    "Dihedral": dihedrals[i],
                    # The upper side of a single fin is on the right in XFLR5, and on the left here
                    "Twist": -twists[i] if is_fin and not is_double_fin else twists[i],
                    "Left_Side_FoilName": xsec.airfoil.name,
                    "Right_Side_FoilName": xsec.airfoil.name,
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

        with open(filename, "w+") as f:
            f.write(xml_string)

        return xml_string

    def export_OpenVSP_vspscript(
        self,
        filename: Path | str,
    ) -> str:
        """
        Export the airplane geometry to a `*.vspscript` file compatible with OpenVSP.

        Control surfaces are shown with their deflections (except for leading-edge devices). A propulsor becomes a
        propeller disk, and also a cylinder if it has a length.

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

        with open(filename, "w+") as f:
            f.write(vspscript_code)

        return vspscript_code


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
            if has_corners[i][side]:
                curve = scipy.interpolate.make_interp_spline(fractions, points, k=1)
                fractions = np.array([])
            else:
                curve = scipy.interpolate.CubicSpline(fractions, points)
            for a, b in itertools.pairwise(corners):
                inside = fractions[(fractions > a + 1e-6) & (fractions < b - 1e-6)]
                edges[i].append(curve(np.concatenate([[a], inside, [b]])))
    return edges


def _mesh_propulsor(propulsor: Propulsor) -> tuple[np.ndarray, np.ndarray]:
    """
    Mesh a propulsor with quadrilaterals, as a flat disk, or as a closed cylinder if it has a length.

    Returns a (points, faces) tuple in standard mesh format; see `mesh_utilities`.
    """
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
