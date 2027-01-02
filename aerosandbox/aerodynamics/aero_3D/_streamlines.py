"""The streamlines of the horseshoe analyses: `VortexLatticeMethod`, `LiftingLine` and `NonlinearLiftingLine`."""

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import aerosandbox.numpy as np
from aerosandbox._callers import _user_stacklevel
from aerosandbox._renamed import guide, with_guide
from aerosandbox.common import _inputs_held, _run_again_if_changed

if TYPE_CHECKING:
    from aerosandbox.geometry import Airplane


class _Streamlines:
    """
    Adds `trace_streamlines()` to an analysis with `get_velocity_at_points()`, once it has run: its `back_left_vertices`
    and `back_right_vertices` are where the streamlines start by default.
    """

    # What the analysis has
    airplane: "Airplane"
    verbose: bool
    back_left_vertices: np.ndarray
    back_right_vertices: np.ndarray
    get_velocity_at_points: Callable[..., np.ndarray]

    def _get_trailing_edges(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the left and right ends of the trailing edges where streamlines start by default, (n, 3) each."""
        return self.back_left_vertices, self.back_right_vertices

    def trace_streamlines(
        self,
        seed_points: np.ndarray | None = None,
        *,
        n_steps: int = 300,
        length: float | None = None,
    ) -> np.ndarray:
        """
        Compute streamlines, starting at specific seed points, after `run()`.

        Uses simple forward-Euler integration with a fixed spatial stepsize (i.e., velocity
        vectors are normalized before ODE integration). After investigation, it's not worth doing
        fancier ODE integration methods (adaptive schemes, RK substepping, etc.), due to the
        near-singular conditions near vortex filaments.

        Parameters
        ----------
        seed_points : np.ndarray | None
            The points where streamlines start, an array of shape (..., 3), in geometry axes [m]. By default, about
            200 points spread evenly along the trailing edges.
        n_steps : int
            The number of points of each streamline, the seed point included. Minimum of 2.
        length : float | None
            The approximate total length of the streamlines desired, in meters: each step is `length / n_steps`
            long. By default, five reference chords of the airplane.

        Returns
        -------
        np.ndarray
            The points of the streamlines, an array of shape (..., n_steps, 3) for seed points of shape (..., 3), in
            geometry axes [m].
        """
        _run_again_if_changed(self, "vortex_strengths")
        if self.verbose:
            print("Calculating streamlines...")
        if length is None:
            length = self.airplane.c_ref * 5
        if seed_points is None:
            left_TE_vertices, right_TE_vertices = self._get_trailing_edges()
            N_streamlines_target = 200
            seed_points_per_panel = np.maximum(
                1, N_streamlines_target // len(left_TE_vertices)
            )

            nondim_node_locations = np.linspace(0, 1, seed_points_per_panel + 1)
            nondim_seed_locations = (
                nondim_node_locations[1:] + nondim_node_locations[:-1]
            ) / 2

            seed_points = np.concatenate(
                [
                    x * left_TE_vertices + (1 - x) * right_TE_vertices
                    for x in nondim_seed_locations
                ]
            )

        points = [np.reshape(seed_points, (-1, 3))]
        if np.shape(points[0])[0] == 0:  # No seed points, so no velocities to evaluate
            points *= n_steps
        with _inputs_held(self):  # Checked above
            for _ in range(len(points), n_steps):
                V = self.get_velocity_at_points(points[-1])
                points.append(
                    points[-1]
                    + length / n_steps * V / np.reshape(np.linalg.norm(V, axis=1), (-1, 1))
                )
        streamlines = np.reshape(
            np.stack(points, axis=-2), (*np.shape(seed_points)[:-1], n_steps, 3)
        )

        if self.verbose:
            print("Streamlines calculated.")

        return streamlines

    def calculate_streamlines(
        self,
        seed_points: np.ndarray | None = None,
        n_steps: int = 300,
        length: float | None = None,
    ) -> np.ndarray:
        """
        Compute streamlines of shape (n_seed_points, 3, n_steps), and keep them as `streamlines`, which `draw()` draws.

        Deprecated, until version 6: use `trace_streamlines()`, whose points have the xyz components last.
        """
        warnings.warn(
            f"`{type(self).__name__}.calculate_streamlines()` is deprecated and works until version 6. Use "
            "`trace_streamlines()`, whose result has the shape (n_seed_points, n_steps, 3), with xyz last, and which "
            "`draw(streamlines=...)` draws." + guide(),
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )
        if seed_points is not None:  # Nx3, as in version 4, also for one point
            seed_points = np.reshape(seed_points, (-1, 3))
        streamlines = np.moveaxis(
            self.trace_streamlines(seed_points, n_steps=n_steps, length=length), -1, -2
        )
        self.streamlines = streamlines
        return streamlines

    def _get_streamlines_to_draw(
        self, streamlines: np.ndarray | None, recalculate: bool
    ) -> np.ndarray:
        """
        Return the streamlines that `draw()` draws, of shape (n, n_steps, 3): those given, of shape (..., n_steps, 3);
        else new ones. As in version 4, those of `calculate_streamlines()`, or that a script set as `self.streamlines`,
        of shape (n, 3, n_steps), are drawn instead of new ones, and calculated again if `recalculate`.
        """
        name = type(self).__name__
        if streamlines is not None:
            if np.ndim(streamlines) < 2 or np.shape(streamlines)[-1] != 3:
                raise ValueError(
                    f"{name}.draw(streamlines=...) takes the points of streamlines as an array of shape "
                    f"(..., n_steps, 3), as `trace_streamlines()` gives them, not {np.shape(streamlines)}. For "
                    "streamlines of shape (n, 3, n_steps), as `calculate_streamlines()` gives them, write "
                    "`np.moveaxis(streamlines, -2, -1)`."
                )
        elif not hasattr(self, "streamlines"):
            streamlines = self.trace_streamlines()
        else:
            if recalculate:
                self.streamlines = np.moveaxis(self.trace_streamlines(), -1, -2)
            if np.ndim(self.streamlines) < 2 or np.shape(self.streamlines)[-2] != 3:
                raise ValueError(
                    f"`{name}.streamlines` holds streamlines of shape (n, 3, n_steps), as `calculate_streamlines()` "
                    f"gives them, not {np.shape(self.streamlines)}. To draw streamlines of shape (..., n_steps, 3), "
                    "as `trace_streamlines()` gives them, write `draw(streamlines=streamlines)`, or "
                    "`np.moveaxis(streamlines, -1, -2)` for this attribute."
                )
            streamlines = np.moveaxis(self.streamlines, -2, -1)
        return np.reshape(streamlines, (-1, *np.shape(streamlines)[-2:]))

    def __getattr__(self, name: str) -> Any:
        """Say where the streamlines are, which `draw()` no longer keeps; Python calls this only for missing attributes."""
        if name == "streamlines":
            raise with_guide(
                AttributeError(
                    f"{type(self).__name__!r} object has no attribute 'streamlines': only the deprecated "
                    "`calculate_streamlines()` keeps them, and `draw()` no longer does. Write `streamlines = "
                    "analysis.trace_streamlines()`, of shape (n, n_steps, 3), and `analysis.draw(streamlines="
                    "streamlines)` to draw them.",
                    name=name,
                    obj=self,
                )
            )
        return super().__getattr__(name)  # ty: ignore[missing-attribute]  # That of `AeroSandboxObject`
