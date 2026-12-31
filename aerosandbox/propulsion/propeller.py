from aerosandbox.common import AeroSandboxObject
from aerosandbox.geometry.airfoil import Airfoil
from aerosandbox.geometry.propulsor import Propulsor
from aerosandbox.numpy.typing import Scalar
from typing import Any, Literal, Sequence
import aerosandbox.numpy as np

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
