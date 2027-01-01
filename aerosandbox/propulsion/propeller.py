from aerosandbox.common import AeroSandboxObject
from aerosandbox.geometry.airfoil import Airfoil
from aerosandbox.geometry.propulsor import Propulsor
from aerosandbox.numpy.typing import Scalar
from typing import TYPE_CHECKING, Any, Literal, Sequence
import aerosandbox.numpy as np

if TYPE_CHECKING:
    from aerosandbox.geometry.wing import Wing

# Blade shape of a typical small propeller: medians over the 79 propellers with a measured geometry in
# Volume 1 of the UIUC Propeller Database, which have diameters of 9 to 19 inches.
# https://m-selig.ae.illinois.edu/props/propDB.html
# Columns: radius / tip radius; chord / tip radius; local geometric pitch / nominal pitch.
_typical_blade = np.array(
    [
        [0.15, 0.154, 0.500],
        [0.20, 0.152, 0.726],
        [0.25, 0.159, 0.954],
        [0.30, 0.166, 1.035],
        [0.40, 0.177, 1.030],
        [0.50, 0.174, 1.031],
        [0.60, 0.165, 1.037],
        [0.70, 0.153, 1.031],
        [0.80, 0.133, 1.014],
        [0.90, 0.101, 0.992],
        [0.95, 0.075, 0.940],
        [1.00, 0.048, 0.883],
    ]
)


class Propeller(Propulsor):
    """
    A propeller or a rotor, given by the cross-sections of its blades.

    A propeller has a number of identical blades. A blade is defined by a list of
    cross-sections, or "xsecs", from the hub to the tip. Each is a PropellerXSec object, with its
    radius, chord, twist and airfoil. The blade is lofted linearly between cross-sections, like a
    Wing.

    A Propeller is a Propulsor, so it can be one of the `propulsors` of an Airplane. To compute its
    thrust and power, see `asb.BladeElementMomentum`. To match it with a motor and a battery, see
    `motor_propeller_battery_performance()` in `aerosandbox.library.propulsion_electric`.

    Examples
    --------
    >>> propeller = asb.Propeller(
    ...     n_blades=2,
    ...     xsecs=[
    ...         asb.PropellerXSec(radius=0.02, chord=0.020, twist_deg=40, airfoil=asb.Airfoil("naca4412")),
    ...         asb.PropellerXSec(radius=0.06, chord=0.025, twist_deg=19, airfoil=asb.Airfoil("naca4412")),
    ...         asb.PropellerXSec(radius=0.12, chord=0.010, twist_deg=10, airfoil=asb.Airfoil("naca4412")),
    ...     ],
    ... )

    If you only know its diameter and pitch:

    >>> import aerosandbox.tools.units as u
    >>> propeller = asb.Propeller.from_diameter_and_pitch(
    ...     diameter=10 * u.inch,
    ...     pitch=5 * u.inch,
    ... )
    """

    # Counts and indices, which fix the layout of the model
    _decides_the_model = ("n_blades",)

    def __init__(
        self,
        name: str | None = "Untitled",
        xyz_c: np.ndarray | Sequence[float] | None = None,
        xyz_normal: np.ndarray | Sequence[float] | None = None,
        xsecs: list["PropellerXSec"] | None = None,
        n_blades: int = 2,
        color: str | tuple[float, float, float] | tuple[float, float, float, float] | None = None,
        analysis_specific_options: dict[type | str, dict[str, Any]] | None = None,
        *,
        rotation: Literal["right", "left"] = "right",
    ):
        """
        Define a new propeller.

        Parameters
        ----------
        name : str | None
            Name of the propeller [optional].
        xyz_c : np.ndarray | Sequence[float] | None
            Center of the propeller's disk, in geometry axes [m]. Defaults to the origin.
        xyz_normal : np.ndarray | Sequence[float] | None
            Direction of the propeller's thrust, in geometry axes. It is normalized internally.
            Defaults to [-1, 0, 0], which is forwards. For a rotor that lifts, use [0, 0, 1].
        xsecs : list["PropellerXSec"] | None
            Cross-sections of a blade, in order from the hub to the tip. At least two. The first one is
            at the edge of the hub, and the last one is at the tip.
        n_blades : int
            Number of blades.
        color : str | tuple[float, float, float] | tuple[float, float, float, float] | None
            Color to use when drawing the airplane. See `asb.Propulsor`.
        analysis_specific_options : dict[type | str, dict[str, Any]] | None
            See `asb.Propulsor`.
        rotation : Literal["right", "left"]
            The sense of rotation, by the right-hand rule about `xyz_normal` (the thrust): "right" turns clockwise, as
            seen from behind. The mirror image of a symmetric part (see `asb.Group`) turns the other way. Only the
            slipstream (`asb.PropellerSlipstream`) depends on it.
        """
        if xsecs is None or len(xsecs) < 2:
            raise ValueError(
                "A Propeller needs at least two cross-sections (`xsecs`), from the hub to the tip. If "
                "you only know its size, use `Propeller.from_diameter_and_pitch()`."
            )

        super().__init__(
            name=name,
            xyz_c=xyz_c,
            xyz_normal=xyz_normal,
            radius=xsecs[-1].radius,
            length=0.0,
            color=color,
            analysis_specific_options=analysis_specific_options,
        )
        if rotation not in ("right", "left"):
            raise ValueError('`rotation` must be "right" or "left".')
        self.xsecs = xsecs
        self.n_blades = n_blades
        self.rotation = rotation

    # Objects from old files don't have it
    rotation = "right"

    def _placed(self, pose, mirror: bool, parent) -> list[Propulsor]:
        """As for `Propulsor`; the mirror image turns the other way."""
        from aerosandbox.geometry.parts import _put

        copies = super()._placed(pose, mirror, parent)
        for image in copies[1:]:
            _put(image, "rotation", "left" if self.rotation == "right" else "right")
        return copies

    def _blade(self, points_per_side: int | None = None) -> "Wing":
        """
        The first blade, a wing in geometry axes, lofted as a wing is (straight between its cross-sections): from the
        hub to the tip along the z-axis of `compute_frame()`, its quarter chord on that radius, its chord at
        `twist_deg` to the disk, its leading edge ahead in the sense of `rotation` and its upper side toward the thrust
        (`xyz_normal`). The others are this one turned about the axis (`_turns()`). With `points_per_side`, its airfoils
        are repaneled to that many points on each side, for drawings.
        """
        from aerosandbox.geometry.parts import _Pose, _placed_parts
        from aerosandbox.geometry.wing import Wing, WingXSec

        sense = 1.0 if self.rotation == "right" else -1.0  # A left-turning propeller's blade is a right one's mirror
        thrust, _, radial = (np.array(v) for v in self.compute_frame())
        airfoils = {}  # Each once
        for x in self.xsecs:
            if id(x.airfoil) not in airfoils:
                airfoils[id(x.airfoil)] = x.airfoil if points_per_side is None else x.airfoil.repanel(n_points_per_side=points_per_side)
        blade = Wing(
            name=self.name,
            xsecs=[
                WingXSec(
                    xyz_le=[-0.25 * xsec.chord * np.cosd(xsec.twist_deg), sense * xsec.radius, 0.25 * xsec.chord * np.sind(xsec.twist_deg)],
                    chord=xsec.chord,
                    twist_deg=xsec.twist_deg,
                    airfoil=airfoils[id(xsec.airfoil)],
                )
                for xsec in self.xsecs
            ],
            color=self.color,
        )
        # The blade's x (its chord, aft) is behind the way it moves; its y along its radius; its z the thrust
        axes = np.stack([sense * np.cross(radial, thrust), sense * radial, thrust], axis=1)
        (placed,) = _placed_parts([blade], Wing, _Pose(np.array(self.xyz_c), axes))
        return placed

    def _turns(self) -> list[float]:
        """The angles [deg] by which each blade is the first one (`_blade()`) turned about the axis through `xyz_c`
        along `xyz_normal`, by the right-hand rule."""
        return [360.0 * k / self.n_blades for k in range(self.n_blades)]

    def _hub(self, root: np.ndarray | None = None) -> Propulsor | None:
        """
        The hub that the blades are drawn on, drawn, not designed: a cylinder along the axis, as deep along it as the
        blades' roots are, whose radius reaches the outer corners of their flat roots, so that each root ends inside it:
        sqrt(r0^2 + (w / 2)^2) for a root at the first cross-section's radius r0, w wide across the axis. `root`: the
        points (n, 3) of the first blade's root section, if known (the others are it turned). None if the blades begin
        at the axis.
        """
        import numpy as onp

        if float(self.xsecs[0].radius) <= 0:
            return None
        thrust = onp.asarray(self.compute_frame()[0], dtype=float)
        if root is None:
            root = self._blade()._skin_outlines()[0][:, 0]
        root = onp.asarray(root, dtype=float) - onp.asarray(self.xyz_c, dtype=float)
        along = root @ thrust
        radius = float(onp.max(onp.linalg.norm(root - along[:, None] * thrust, axis=1)))
        start = onp.asarray(self.xyz_c, dtype=float) + float(along.min()) * thrust
        return Propulsor(name=self.name, xyz_c=start, xyz_normal=thrust, radius=radius, length=float(onp.ptp(along)), color=self.color)

    def mesh_body(self, method: Literal["quad", "tri"] = "quad", chordwise_resolution: int = 12) -> tuple[np.ndarray, np.ndarray]:
        """
        Mesh the surfaces of the blades, each lofted as a wing is (see `Wing.mesh_body()`), and of the hub: from the hub
        to the tip, their quarter chords on the radii, their chords at `twist_deg` to the disk, their leading edges ahead
        in the sense of `rotation` and their upper sides toward the thrust. The first blade points along the z-axis of
        `compute_frame()`, the others follow evenly around the disk. The hub is drawn, not designed: a closed cylinder
        along the axis, as deep along it as the blades' roots are, whose radius reaches the outer corners of their flat
        roots, so that each root ends inside it; none if they begin at the axis. `draw()`, `draw_wireframe()`,
        `ThreeView` and `generate_cadquery_geometry()` of an airplane show the same.

        Experimental: its names, arguments and results may change in any 5.x release.

        Parameters
        ----------
        method : Literal["quad", "tri"]
            Quadrilaterals or triangles, as `Wing.mesh_body()`.
        chordwise_resolution : int
            The number of points along each side of each airfoil, as `Wing.mesh_body()`.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            (points, faces) in the standard mesh format (see `aerosandbox.geometry.mesh_utilities`), in geometry axes.
        """
        from aerosandbox.geometry import mesh_utilities
        from aerosandbox.geometry.airplane import _mesh_propulsor

        blade = self._blade()
        points, faces = blade.mesh_body(method=method, chordwise_resolution=chordwise_resolution)
        meshes = [(self._turned(points, angle), faces) for angle in self._turns()]
        hub = self._hub(points.reshape(-1, len(self.xsecs), 3)[:, 0])  # (point, xsec, xyz)
        if hub is not None:
            hub_points, hub_faces = _mesh_propulsor(hub)
            if method == "tri":
                hub_faces = np.concatenate([hub_faces[:, [0, 1, 2]], hub_faces[:, [0, 2, 3]]])
            meshes.append((hub_points, hub_faces))
        return mesh_utilities.stack_meshes(*meshes)

    def _turned(self, points: np.ndarray, angle_deg: float) -> np.ndarray:
        """Points (..., 3) turned by an angle [deg] about the propeller's axis, by the right-hand rule (Rodrigues)."""
        axis = np.array(self.compute_frame()[0])
        c, s = np.cosd(angle_deg), np.sind(angle_deg)
        r = points - np.array(self.xyz_c)
        along = np.sum(r * axis, axis=-1, keepdims=True) * axis
        return np.array(self.xyz_c) + c * r + s * np.cross(axis + 0 * r, r) + (1 - c) * along

    def __repr__(self) -> str:
        return (
            f"Propeller '{self.name}' ({self.n_blades} blades, radius: {self.radius}, "
            f"{len(self.xsecs)} xsecs, xyz_c: {self.xyz_c})"
        )

    @classmethod
    def from_diameter_and_pitch(
        cls,
        diameter: Scalar,
        pitch: Scalar,
        airfoil: Airfoil | None = None,
        **kwargs,
    ) -> "Propeller":
        """
        Make a typical small propeller, as used on model airplanes and drones, from its size.

        The size of such propellers is usually given in inches, as diameter x pitch. For example, a
        "10x5" propeller has a diameter of 10 inches and a pitch of 5 inches.

        The chord and the twist along the blade are typical of those measured on 79 propellers in the
        UIUC Propeller Database. Propellers of the same size differ, so this is right only on average.
        Compared with wind tunnel data for 77 of them, the median error of thrust and power is 12% in
        static conditions, and 12 to 20% in forward flight, up to the best efficiency. For 1 propeller in
        10, it is more than 35%, and more than 50% at the best efficiency. Real slow-flyer propellers,
        with their thin wide blades, give about 45% more thrust than this. If you need more accurate
        results, measure the blade, and use the normal constructor.

        Parameters
        ----------
        diameter : Scalar
            Diameter of the propeller [m].
        pitch : Scalar
            Nominal pitch [m]: the distance that the propeller would advance per revolution if it
            moved through a solid.
        airfoil : Airfoil | None
            Airfoil of the blade, at all radii. Defaults to a NACA 4412.
        **kwargs
            Passed to the normal constructor: `n_blades` (2 by default), `name`, `xyz_c`, etc.

        Returns
        -------
        Propeller
            The propeller.
        """
        if airfoil is None:
            airfoil = Airfoil("naca4412")

        return cls(
            xsecs=[
                PropellerXSec(
                    radius=r * diameter / 2,
                    chord=c * diameter / 2,
                    twist_deg=np.arctan2d(p * pitch, np.pi * r * diameter),
                    airfoil=airfoil,
                )
                for r, c, p in _typical_blade
            ],
            **kwargs,
        )


class PropellerXSec(AeroSandboxObject):
    """
    A cross-section ("X-section") of a propeller blade: its radius, chord, twist and airfoil.
    """

    def __init__(
        self,
        radius: Scalar,
        chord: Scalar,
        *,
        twist_deg: Scalar,
        airfoil: Airfoil,
    ):
        """
        Define a new cross-section of a propeller blade.

        Parameters
        ----------
        radius : Scalar
            Distance from the propeller's axis to this cross-section [m].
        chord : Scalar
            Chord of the blade [m].
        twist_deg : Scalar
            Angle between the chord line and the propeller's disk [degrees]. Also called the pitch angle,
            or beta.
        airfoil : Airfoil
            Airfoil of the blade at this cross-section.
        """
        self.radius = radius
        self.chord = chord
        self.twist_deg = twist_deg
        self.airfoil = airfoil

    def __repr__(self) -> str:
        return (
            f"PropellerXSec (radius: {self.radius}, chord: {self.chord}, twist_deg: {self.twist_deg}, "
            f"airfoil: {self.airfoil.name})"
        )
