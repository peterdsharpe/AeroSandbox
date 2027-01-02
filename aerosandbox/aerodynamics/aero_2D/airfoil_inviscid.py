import itertools
import warnings
from typing import TYPE_CHECKING
from aerosandbox.tools._drawing_style import _drawing_style

from aerosandbox.common import ImplicitAnalysis, _has_pandas, _user_stacklevel, _without_pandas
from aerosandbox.geometry import Airfoil
from aerosandbox.performance import OperatingPoint
from aerosandbox.aerodynamics.aero_2D.singularities import (
    calculate_induced_velocity_line_singularities,
)
import aerosandbox.numpy as np

if TYPE_CHECKING:
    import matplotlib.axes
    from aerosandbox.optimization.opti import Opti


class AirfoilInviscid(ImplicitAnalysis):
    """
    A panel method for the inviscid, incompressible flow around one or several airfoils.

    It includes ground effect, and the influence of several airfoils on each other. It has no
    boundary layer, so it gives no drag and no stall. For these, and for compressibility, use
    `Airfoil.get_aero_from_neuralfoil()` or `XFoil`.

    Key outputs:

    * AirfoilInviscid.CL: the lift coefficient. With several airfoils, this is the lift of all of
      them together, normalized by the chord of the first one.

    * AirfoilInviscid.airfoils[i].CL: the lift coefficient of an airfoil, normalized by its own
      chord.

    Before version 5, these were `Cl`, which works until version 6.
    """

    _private_data = ("_basis",)  # For a batch, the two flows that it is made of; see `AeroSandboxObject`
    _old_names = {"Cl": "CL"}  # The name of version 4

    @ImplicitAnalysis.initialize
    def __init__(
        self,
        airfoil: Airfoil | list[Airfoil],
        op_point: OperatingPoint,
        ground_effect: bool = False,
        *,
        opti: "Opti | None" = None,
    ):
        """
        Initialize and set up the inviscid airfoil analysis.

        Parameters
        ----------
        airfoil : Airfoil | list[Airfoil]
            The airfoil(s) to analyze. They must not overlap.
        op_point : OperatingPoint
            The operating point (e.g., velocity and angle of attack) to analyze at, or a batch of them: then the results,
            such as `CL` and `calculate_velocity()`, have the shape of the batch first.
        ground_effect : bool
            Whether to model ground effect by adding a mirror image of the singularity
            elements, mirrored about the y=0 line. The air must flow along the ground, so use
            `alpha_deg=0`, and turn the airfoils with `Airfoil.rotate()` instead.
        opti : Opti | None
            The optimization problem to add the unknowns and the equations to, by keyword. Found from the
            variables in the other arguments, so needed only where they have none. Then this does not solve
            them: after `sol = opti.solve()`, use `sol(analysis)`. Without one, it is solved at once.
        """
        if (
            ground_effect
            and not np.is_symbolic(op_point.alpha_deg)
            and np.any(op_point.alpha_deg != 0)
        ):
            warnings.warn(
                "With an angle of attack, the air flows through the ground. Use `alpha_deg=0`, and turn the airfoils "
                "with `Airfoil.rotate()` instead.",
                stacklevel=_user_stacklevel(),
            )

        if isinstance(airfoil, Airfoil):
            airfoil = [airfoil]

        # Copies, since this analysis stores its unknowns and results on the airfoils
        self.airfoils = [a.copy() for a in airfoil]

        self.op_point = op_point._map_inputs(_without_pandas) if _has_pandas(op_point) else op_point

        self.ground_effect = ground_effect

        # A batch of operating points: the flow is linear in the freestream, so it is that of two, along x and along y,
        # in their proportions: the same equations with two right-hand sides, solved in one problem.
        self._basis = None
        if op_point._batch_shape() != ():
            with warnings.catch_warnings():  # (The one along y flows through the ground, but only as a part)
                warnings.filterwarnings("ignore", "With an angle of attack")
                self._basis = tuple(
                    AirfoilInviscid(airfoil, OperatingPoint(velocity=1.0, alpha_deg=angle), ground_effect, opti=self.opti)
                    for angle in (0.0, 90.0)
                )
            V, cos, sin = self._freestream(axis=True)  # The points of each airfoil along an axis of their own, last
            for i, a in enumerate(self.airfoils):
                gamma_x, gamma_y = (basis.airfoils[i].gamma for basis in self._basis)
                a.gamma = V * (cos * gamma_x + sin * gamma_y)
                a.sigma = np.zeros(a.n_points())
        else:
            self._check_for_overlap()
            self._setup_unknowns()
            self._enforce_governing_equations()
        self._calculate_forces()

    def __repr__(self):
        return (
            self.__class__.__name__
            + "(\n\t"
            + "\n\t".join(
                [
                    f"airfoils={self.airfoils}",
                    f"op_point={self.op_point}",
                ]
            )
            + "\n)"
        )

    def _check_for_overlap(self):
        """If airfoils overlap, or cross the ground, the equations still have a solution, but a meaningless one."""
        if any(np.is_symbolic(airfoil.coordinates) for airfoil in self.airfoils):
            return
        for a, b in itertools.permutations(self.airfoils, 2):
            if np.any(a.contains_points(b.x(), b.y())):
                raise ValueError(f"The airfoils {a.name} and {b.name} overlap.")
        if self.ground_effect:
            for airfoil in self.airfoils:
                if np.min(airfoil.y()) < 0 < np.max(airfoil.y()):
                    raise ValueError(
                        f"The airfoil {airfoil.name} crosses the ground, y=0."
                    )

    def _setup_unknowns(self):
        for airfoil in self.airfoils:
            airfoil.gamma = self.opti.variable(
                init_guess=0, scale=self.op_point.velocity, shape=airfoil.n_points()
            )
            airfoil.sigma = np.zeros(airfoil.n_points())

    def _has_sharp_trailing_edge(self, airfoil: Airfoil) -> bool:
        """
        Whether the trailing-edge gap is negligible. (The threshold is that of XFoil.) For a shape
        with variables, the initial guess decides.
        """
        gap = airfoil.TE_thickness / self._get_chord(airfoil)
        return self.opti.initial()(gap) < 1e-4

    @staticmethod
    def _get_chord(airfoil: Airfoil) -> float:
        """The largest distance from the trailing edge, as in `Airfoil.normalize()`."""
        x_TE = (airfoil.x()[0] + airfoil.x()[-1]) / 2
        y_TE = (airfoil.y()[0] + airfoil.y()[-1]) / 2
        return np.max((airfoil.x() - x_TE) ** 2 + (airfoil.y() - y_TE) ** 2) ** 0.5

    @staticmethod
    def _get_trailing_edge_bisector(airfoil: Airfoil) -> np.ndarray:
        """The unit vector that points aft from the trailing edge, halfway between the surfaces."""
        coordinates = airfoil._known_coordinates()
        upper = coordinates[0, :] - coordinates[1, :]
        lower = coordinates[-1, :] - coordinates[-2, :]
        bisector = upper / np.linalg.norm(upper) + lower / np.linalg.norm(lower)
        return bisector / np.linalg.norm(bisector)

    def _get_trailing_edge_strengths(self, airfoil: Airfoil) -> tuple:
        """
        The strengths of the vortex and the source on the panel across an open trailing edge.

        These let the flow leave the trailing edge along its bisector. From: Mark Drela, "XFOIL: An
        Analysis and Design System for Low Reynolds Number Airfoils", 1989.
        """
        s = self._get_trailing_edge_bisector(airfoil)
        coordinates = airfoil._known_coordinates()
        gap = coordinates[0, :] - coordinates[-1, :]
        t = gap / np.linalg.norm(gap)
        gamma_TE = -airfoil.gamma[0] * (s[0] * t[0] + s[1] * t[1])
        sigma_TE = airfoil.gamma[0] * (s[0] * t[1] - s[1] * t[0])
        return gamma_TE, sigma_TE

    def calculate_velocity(
        self,
        x_field,
        y_field,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate the flowfield velocity at the given field points.

        Sums the freestream velocity with the velocities induced by the singularity elements
        on each airfoil surface (plus their mirror images, if `ground_effect` is True).

        Parameters
        ----------
        x_field
            x-coordinates of the field points where the velocity is evaluated.
        y_field
            y-coordinates of the field points where the velocity is evaluated.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            The x- and y-components (u, v) of the velocity at each field point.
        """
        return self._calculate_velocity(x_field, y_field)

    def _freestream(self, axis: bool = False) -> tuple:
        """The speed, and the cosine and sine of the angle of attack: with an axis more at the end, if `axis`."""
        values = self.op_point.velocity, np.cosd(self.op_point.alpha_deg), np.sind(self.op_point.alpha_deg)
        return tuple(np.reshape(x, np.shape(x) + (1,)) for x in values) if axis else values

    def _calculate_velocity(self, x_field, y_field, without: Airfoil | None = None, axis: bool = False):
        """
        Like `calculate_velocity()`, but if desired, without the influence of one of the airfoils on itself. For a batch,
        with `axis`, the field points are along an axis of their own, after those of the batch.
        """
        if self._basis is not None:  # A batch: the flows of the freestream along x and along y, in their proportions
            i = next((i for i, a in enumerate(self.airfoils) if a is without), None)
            (u_x, v_x), (u_y, v_y) = (
                basis._calculate_velocity(x_field, y_field, None if i is None else basis.airfoils[i])
                for basis in self._basis
            )
            V, cos, sin = self._freestream(axis)
            return V * (cos * u_x + sin * u_y), V * (cos * v_x + sin * v_y)
        u_field = self.op_point.velocity * np.cosd(self.op_point.alpha_deg)
        v_field = self.op_point.velocity * np.sind(self.op_point.alpha_deg)

        for airfoil in self.airfoils:
            ### The vortices and sources on the surface, and across an open trailing edge
            x, y = airfoil.x(), airfoil.y()
            elements = [(x, y, airfoil.gamma, airfoil.sigma)]
            if not self._has_sharp_trailing_edge(airfoil):
                gamma_TE, sigma_TE = self._get_trailing_edge_strengths(airfoil)
                ends = np.array([0, -1])
                elements.append(
                    (x[ends], y[ends], gamma_TE * np.ones(2), sigma_TE * np.ones(2))
                )

            ### Add the influence of these, and of their mirror images in the ground
            for sign in [1, -1] if self.ground_effect else [1]:
                if sign == 1 and airfoil is without:
                    continue
                for x_panels, y_panels, gamma, sigma in elements:
                    u, v = calculate_induced_velocity_line_singularities(
                        x_field=x_field,
                        y_field=y_field,
                        x_panels=x_panels,
                        y_panels=sign * y_panels,
                        gamma=sign * gamma,
                        sigma=sigma,
                    )
                    u_field = u_field + u
                    v_field = v_field + v

        return u_field, v_field

    def _enforce_governing_equations(self):
        for airfoil in self.airfoils:
            ### Compute normal velocities at the middle of each panel
            x_midpoints = (airfoil.x()[1:] + airfoil.x()[:-1]) / 2
            y_midpoints = (airfoil.y()[1:] + airfoil.y()[:-1]) / 2

            panel_dx = np.diff(airfoil.x())
            panel_dy = np.diff(airfoil.y())
            panel_length = (panel_dx**2 + panel_dy**2) ** 0.5

            xp_hat_x = panel_dx / panel_length  # x-coordinate of the xp_hat vector
            xp_hat_y = panel_dy / panel_length  # y-coordinate of the yp_hat vector

            yp_hat_x = -xp_hat_y
            yp_hat_y = xp_hat_x

            ### Also compute the velocity at a point just inside the trailing edge
            bisector = self._get_trailing_edge_bisector(airfoil)
            inside = airfoil.coordinates[0, :] - 0.1 * panel_length[0] * bisector

            u, v = self.calculate_velocity(
                x_field=np.concatenate([x_midpoints, inside[[0]]]),
                y_field=np.concatenate([y_midpoints, inside[[1]]]),
            )

            normal_velocities = u[:-1] * yp_hat_x + v[:-1] * yp_hat_y

            ### Add in flow tangency constraint
            if self._has_sharp_trailing_edge(airfoil):
                # Here, the first and the last panel almost coincide, and so do their constraints. So, as in XFoil,
                # replace one: the sum of the two, by zero velocity just inside the trailing edge.
                self.opti.subject_to(
                    [
                        normal_velocities[1:-1] == 0,
                        normal_velocities[0] - normal_velocities[-1] == 0,
                        u[-1] * bisector[0] + v[-1] * bisector[1] == 0,
                    ]
                )
            else:
                self.opti.subject_to(normal_velocities == 0)

            ### Add in Kutta condition
            self.opti.subject_to(airfoil.gamma[0] + airfoil.gamma[-1] == 0)

    def _calculate_forces(self):
        """
        Compute the lift by the Kutta-Joukowski theorem, for each panel in the flow that its airfoil does not cause
        itself: the freestream, and the influence of the other airfoils and of the ground.
        """
        batch, chords = self._basis is not None, []
        _, cos, sin = self._freestream(axis=batch)  # For a batch, the panels along an axis of their own, last
        for airfoil in self.airfoils:
            x, y = airfoil.x(), airfoil.y()
            length = (np.diff(x) ** 2 + np.diff(y) ** 2) ** 0.5
            circulation = (airfoil.gamma[..., 1:] + airfoil.gamma[..., :-1]) / 2 * length
            u, v = self._calculate_velocity(
                x_field=(x[1:] + x[:-1]) / 2,
                y_field=(y[1:] + y[:-1]) / 2,
                without=airfoil,
                axis=batch,
            )
            airfoil.vorticity = np.sum(circulation, axis=-1)
            lift = np.sum(circulation * (u * cos + v * sin), axis=-1)
            chords.append(self._get_chord(airfoil))
            airfoil.CL = 2 * lift / (self.op_point.velocity**2 * chords[-1])

        self.total_vorticity = sum([airfoil.vorticity for airfoil in self.airfoils])
        self.CL = (
            sum(a.CL * chord for a, chord in zip(self.airfoils, chords)) / chords[0]
        )

    @_drawing_style()
    def draw_streamlines(
        self, res=200, show=True, *, ax: "matplotlib.axes.Axes | None" = None
    ) -> "matplotlib.axes.Axes":
        """
        Draw the streamlines of the flowfield around the airfoil(s) using matplotlib.

        Parameters
        ----------
        res
            Resolution, given as the number of gridpoints in the y-direction. The number of
            x-direction gridpoints is scaled to match the plot's aspect ratio.
        show
            Whether to show the plot after drawing it (via `plt.show()`).
        ax : matplotlib.axes.Axes | None
            The axes to draw on. None: those of a new figure.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on.
        """
        import matplotlib.pyplot as plt
        import aerosandbox.tools._pretty_plots as p

        if ax is None:
            _, ax = plt.subplots(1, 1, figsize=(6.4, 4.8), dpi=200)
        plt.sca(ax)

        plt.xlim(-0.5, 1.5)
        plt.ylim(-0.5, 0.5)
        xrng = np.ptp(ax.get_xlim())
        yrng = np.ptp(ax.get_ylim())

        x = np.linspace(*ax.get_xlim(), int(np.round(res * xrng / yrng)))
        y = np.linspace(*ax.get_ylim(), res)

        X, Y = np.meshgrid(x, y)
        shape = X.shape
        X = X.flatten()
        Y = Y.flatten()

        U, V = self.calculate_velocity(X, Y)
        X = X.reshape(shape)
        Y = Y.reshape(shape)
        U = U.reshape(shape)
        V = V.reshape(shape)

        # NaN out any points inside the airfoil
        for airfoil in self.airfoils:
            contains = np.asarray(airfoil.contains_points(X, Y))  # An array, since X and Y are
            U[contains] = np.nan
            V[contains] = np.nan

        speed = (U**2 + V**2) ** 0.5 / self.op_point.velocity
        # Cp = 1 - speed**2

        ### Draw the airfoils
        for airfoil in self.airfoils:
            plt.fill(airfoil.x(), airfoil.y(), "k", linewidth=0, zorder=4)

        plt.streamplot(
            x,
            y,
            U,
            V,
            color=speed,
            density=2.5,
            arrowsize=0,
            cmap=p.mpl.colormaps.get_cmap("coolwarm_r"),
        )
        CB = plt.colorbar(
            orientation="horizontal",
            shrink=0.8,
            aspect=40,
        )
        CB.set_label(r"Relative Airspeed ($U/U_\infty$)")
        plt.clim(0.6, 1.4)

        plt.gca().set_aspect("equal", adjustable="box")
        plt.xlabel(r"$x/c$")
        plt.ylabel(r"$y/c$")
        plt.title(r"Inviscid Airfoil: Flow Field")
        plt.tight_layout()
        if show:
            plt.show()
        return ax

    def draw_cp(self, show=True, *, ax: "matplotlib.axes.Axes | None" = None) -> "matplotlib.axes.Axes":
        """
        Draw the surface pressure coefficient distribution of the airfoil(s) using matplotlib.

        Parameters
        ----------
        show
            Whether to show the plot after drawing it (via `plt.show()`).
        ax : matplotlib.axes.Axes | None
            The axes to draw on. None: those of a new figure.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on.
        """
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(1, 1, figsize=(6.4, 4.8), dpi=200)
        plt.sca(ax)
        for airfoil in self.airfoils:
            surface_speeds = airfoil.gamma / self.op_point.velocity
            C_p = 1 - surface_speeds**2

            plt.plot(airfoil.x(), C_p)

        plt.ylim(-4, 1.1)
        plt.gca().invert_yaxis()
        plt.xlabel(r"$x/c$")
        plt.ylabel(r"$C_p$")
        plt.title(r"$C_p$ on Surface")
        plt.tight_layout()
        if show:
            plt.show()
        return ax


if __name__ == "__main__":
    a = AirfoilInviscid(
        airfoil=[
            # Airfoil("naca4408")
            #     .repanel(50)
            Airfoil("e423").repanel(n_points_per_side=50),
            Airfoil("naca6408")
            .repanel(n_points_per_side=50)
            .scale(0.4, 0.4)
            .rotate(np.radians(-25))
            .translate(0.9, -0.05),
        ],
        op_point=OperatingPoint(
            velocity=1,
            alpha_deg=5,
        ),
    )
    a.draw_streamlines()
    a.draw_cp()

    from aerosandbox import Opti

    opti2 = Opti()
    b = AirfoilInviscid(
        airfoil=Airfoil("naca4408"),
        op_point=OperatingPoint(velocity=1, alpha_deg=5),
        opti=opti2,
    )
