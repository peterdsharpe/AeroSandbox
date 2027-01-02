"""
Reads and writes OpenVSP models (`.vsp3`) without OpenVSP.

This is used through `asb.Airplane.from_OpenVSP()` and `asb.Airplane.export_OpenVSP()`; see these for
documentation.

There is no description of the format. What is here was found from files of OpenVSP 3.57 and earlier versions, and
from the shapes that OpenVSP makes of them. A model is an XML file with a list of parts (`Geom`), which have:

- Named numbers. We read a part's position in the airplane, so it makes no difference what it is attached to.
- For wings and bodies, a list of cross-sections (`XSec`), each with a curve that has a type and more numbers.
  For bodies, this includes the slopes of the smooth skin at the four sides of each cross-section.
"""

import itertools
import warnings
from aerosandbox._callers import _user_stacklevel
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from aerosandbox._files import _path

from scipy.interpolate import BPoly
from scipy.spatial.transform import Rotation

import aerosandbox.numpy as np
from aerosandbox.common import _get_numbers, _refuse_derivatives
from aerosandbox.geometry.airfoil import Airfoil, KulfanAirfoil
from aerosandbox.geometry.airplane import Airplane
from aerosandbox.geometry.fuselage import (
    Fuselage,
    FuselageXSec,
    _compute_frame_from_normal,
)
from aerosandbox.geometry.propulsor import Propulsor
from aerosandbox.geometry.wing import Wing, WingXSec

# What is left out of a wing or a body if one of these numbers is larger than the limit, or less than minus the limit
_LEFT_OUT = [
    (
        "curved (blended) edges; read as straight",
        "InLEMode OutLEMode InTEMode OutTEMode",
        0,
    ),
    ("round or sharp tips and ends; read as flat", "CapUMinOption CapUMaxOption", 1),
    (
        "flaps, trims, and thick edges in the shape of a cross-section; left out",
        "TE_Flap_Type LE_Trim_Type TE_Trim_Type LE_Close_Type TE_Close_Type Chevron_Type",
        0,
    ),
    (
        "round corners, skew, flat parts, and turns of cross-sections; left out",
        "Theta ShiftLE LERadiusType FlatUp FlatLow RoundRect_Skew RoundRect_VSkew",
        0,
    ),
]


class _LostByPart(dict):
    """Collects what is lost, as a list of names of parts for each message, to give it in a single warning."""

    def add(self, message: str, name: str) -> None:
        names = self.setdefault(message, [])
        if repr(name) not in names:
            names.append(repr(name))

    def warn(self, action: str) -> None:
        if self:
            warnings.warn(
                f"AeroSandbox {action}, but some of it needs your attention:\n"
                + "\n".join(
                    f"  - {', '.join(names)}: {message}."
                    for message, names in self.items()
                ),
                stacklevel=_user_stacklevel(),
            )


##### Airfoils and cross-sections

# Half of the thickness of the NACA 63, 64, 65, 66, 67, 63A, 64A, and 65A airfoils, as weights of Bernstein polynomials
# for each unit of thickness. Fitted to the airfoils of OpenVSP with 12% thickness.
_SIX_SERIES_WEIGHTS = np.array(
    [
        [1.135, 1.149, 1.427, 1.276, 1.461, 0.940, 1.040, 0.168],
        [1.113, 1.046, 1.407, 1.307, 1.592, 0.821, 1.240, 0.186],
        [1.033, 0.927, 1.661, 0.595, 2.606, 0.310, 1.755, 0.170],
        [1.028, 0.712, 2.056, -0.071, 2.888, 0.916, 1.918, 0.386],
        [1.087, 0.820, 1.523, 0.932, 1.618, 1.627, 2.581, 0.547],
        [1.118, 1.155, 1.372, 1.305, 1.459, 1.103, 1.102, 1.009],
        [1.096, 1.062, 1.362, 1.314, 1.557, 1.059, 1.190, 1.016],
        [1.062, 0.880, 1.672, 0.674, 2.304, 0.812, 1.519, 1.071],
    ]
)


def _bezier(points: list, x: np.ndarray) -> np.ndarray:
    """Evaluate a Bezier curve, of which `points` are the control points, at the fractions `x`."""
    return BPoly(np.array(points)[:, None], [0, 1])(x)


def _camber_4_digit(x, camber, location):
    front = x < location
    scale = camber / np.where(front, location, 1 - location) ** 2
    return scale * (np.where(front, 0, 1 - 2 * location) + 2 * location * x - x**2)


def _camber_5_digit(x, cl, location):
    """The camber line of NACA Report 537, such as that of the NACA 23012, with cl = 0.3 and location = 0.15."""
    r = location
    for _ in range(100):  # The camber has its maximum at `location`
        r = location / (1 - (r / 3) ** 0.5)
    q = (3 * r - 7 * r**2 + 8 * r**3 - 4 * r**4) / (r - r**2) ** 0.5
    q = q - 1.5 * (1 - 2 * r) * (np.pi / 2 - np.arcsin(1 - 2 * r))
    front = x**3 - 3 * r * x**2 + r**2 * (3 - r) * x
    return cl / q * np.where(x < r, front, r**3 * (1 - x))


def _camber_6_series(x, cl, a):
    """The camber line with a constant load up to x = a, and a linear one to zero from there (NACA Report 824)."""

    def x2logx(x):  # Is zero at x = 0
        return x**2 * np.log(np.maximum(x, 1e-12))

    if a > 0.999:
        return -cl / (4 * np.pi) * sum(np.log(np.maximum(s, 1e-12)) * s for s in (x, 1 - x))  # fmt: skip
    g = -(x2logx(a) / 2 - a**2 / 4 + 1 / 4) / (1 - a)
    h = (x2logx(1 - a) / 2 - (1 - a) ** 2 / 4) / (1 - a) + g
    y = x2logx(abs(a - x)) / 2 - x2logx(1 - x) / 2 + (1 - x) ** 2 / 4 - (a - x) ** 2 / 4
    x_log_x = x * np.log(np.maximum(x, 1e-12))
    return cl / (2 * np.pi * (a + 1)) * (y / (1 - a) - x_log_x + g - h * x)


def _read_numbers(curve: ET.Element, tag: str) -> np.ndarray:
    text = curve.findtext(f".//{tag}")
    if text is None:
        raise ValueError(f"An airfoil of the file has no `{tag}`.")
    return np.array(text.replace(",", " ").split(), dtype=float)


def _read_airfoil(xml: ET.Element, curve: dict, kind: int, note: Callable) -> Airfoil:
    """Return the airfoil of a cross-section of a wing, with a chord of 1."""
    t = curve.get("ThickChord", 0.1)
    x = np.cosspace(0, 1, 80)
    x[0] = 0
    if kind in (
        7,
        8,
        15,
        16,
        17,
        18,
    ):  # NACA airfoils: a thickness around a camber line
        # The 4- and 5-digit airfoils have the same thickness, and end sharp or not
        a4 = 0.1036 if curve.get("SharpTEFlag", 1) else 0.1015
        y = 0.2969 * x**0.5 - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - a4 * x**4
        y = 5 * t * y
        if kind in (7, 15):
            camber, location = curve["Camber"], curve["CamberLoc"]
            digits = f"{camber * 100:.0f}{location * 10 * (camber > 0):.0f}"
            line = _camber_4_digit(x, camber, location)
        elif kind in (16, 17):
            cl, location = curve["IdealCl"], curve["CamberLoc"]
            digits = f"{cl * 20 / 3:.0f}{location * 20:.0f}0"
            line = _camber_5_digit(x, cl, location)
        elif kind == 8:
            series, cl = int(curve["Series"]), curve["IdealCl"]
            digits = f"6{3 + series % 5}{'A' * (series > 4)}-{cl * 10:.0f}"
            line = _camber_6_series(x, cl, curve["A"] if series < 5 else 0.8)
            y = t * x**0.5 * (1 - x) * _bezier(_SIX_SERIES_WEIGHTS[series], x)
        else:
            digits, line = "16-0", _camber_6_series(x, curve["IdealCl"], 1)
        if kind in (15, 17, 18):
            note(
                "NACA 16-series or modified airfoils; read with the thickness of the 4-digit ones"
            )
        name = f"NACA {digits}{t * 100:02.0f}"
        normal = np.stack([-np.gradient(line, x), np.ones(len(x))], axis=1)
        offset = y[:, None] * normal / np.linalg.norm(normal, axis=1, keepdims=True)
        line = np.stack([x, line], axis=1)
        coordinates = np.concatenate([(line + offset)[::-1], (line - offset)[1:]])
    elif kind in (9, 10):  # Two arcs, or a diamond
        name = "Biconvex" if kind == 9 else "Wedge"
        top = curve.get("ThickLoc", 0.5)
        y = 2 * t * x * (1 - x) if kind == 9 else np.interp(x, [0, top, 1], [0, t / 2, 0])  # fmt: skip
        half = np.stack([x, y], axis=1)
        coordinates = np.concatenate([half[::-1], half[1:] * np.array([1, -1])])
    elif kind == 12:
        name = (xml.findtext(".//AirfoilName") or "From a file").strip()
        upper, lower = (
            _read_numbers(xml, tag).reshape(-1, 3)[:, :2]
            for tag in ("UpperPnts", "LowerPnts")
        )
        coordinates = np.concatenate([upper[::-1], lower[1:]])
    elif kind == 13:
        name = "CST"
        upper, lower = (
            [curve[f"{side}_{i}"] for i in range(int(curve[f"{degree}Degree"]) + 1)]
            for side, degree in (("Au", "Up"), ("Al", "Low"))
        )
        coordinates = KulfanAirfoil(name, lower, upper, 0, 0).coordinates
    else:
        note("round cross-sections of a wing; read as airfoils with the same outline")
        name = "Round"
        coordinates = _get_outline(curve, kind, note)
        coordinates = coordinates / np.ptp(coordinates[:, 0]) + np.array([0.5, 0])
        i_te = np.argmax(coordinates[:, 0])
        coordinates = np.concatenate([coordinates[i_te:], coordinates[: i_te + 1]])

    if curve.get("Invert", 0):
        coordinates = (coordinates * np.array([1, -1]))[::-1]
    is_new = np.linalg.norm(np.diff(coordinates, axis=0), axis=1) > 1e-9
    return Airfoil(name, coordinates[np.append(True, is_new)])


def _get_outline(curve: dict, kind: int, note: Callable) -> np.ndarray:
    """Return points counterclockwise around a cross-section of a body, relative to the center of its box."""

    def find(*names):  # Their full names contain the kind of the curve
        return next((v for k, v in curve.items() if k.endswith(names)), 0)

    if kind == 0:
        return np.zeros((1, 2))
    w, h = find("Width", "Diameter", "Chord"), find("Height", "Diameter")
    if "Chord" in curve:
        w, h = curve["Chord"], curve["Chord"] * curve["ThickChord"]
    half = np.array([w, h]) / 2
    angles = np.linspace(0, 2 * np.pi, 121)[:-1]
    cos, sin = np.cos(angles).round(12), np.sin(angles).round(12)

    if (
        kind == 3
    ):  # A superellipse: its lower half can have other exponents, and its widest part another height
        is_top = (sin >= 0) | (curve.get("Super_TopBotSym", 1) > 0)
        m = np.where(is_top, curve["Super_M"], curve.get("Super_M_bot", 2))
        n = np.where(is_top, curve["Super_N"], curve.get("Super_N_bot", 2))
        cos = np.sign(cos) * abs(cos) ** (2 / m)
        sin = np.sign(sin) * abs(sin) ** (2 / n)
        sin = sin + curve.get("Super_MaxWidthLoc", 0) * (1 - abs(sin))
    elif kind == 4:  # A rectangle with round corners
        radius = min(curve["RoundRectXSec_Radius"], *half)
        circle = np.stack([cos, sin], axis=1)
        return np.sign(circle) * (half - radius) + radius * circle
    elif (
        kind == 5
    ):  # Two cubic Bezier curves on each side, given by the angles and "strengths" of their ends

        def handle(name, length, angle):
            strength = curve[f"{name}Str"] * length / 3
            return strength * np.array([np.cosd(angle), np.sind(angle)])

        top, bottom = np.array([0, h / 2]), np.array([0, -h / 2])
        side = np.array([w / 2, curve["MaxWidthLoc"] * h / 2])
        low = [bottom + handle("Bot", w, 0), side - handle("Low", h, curve["BotTanAngle"])]  # fmt: skip
        up = [side + handle("Up", h, 180 - curve["TopTanAngle"]), top + handle("Top", w, 0)]  # fmt: skip
        u = np.linspace(0, 1, 30)
        right = np.concatenate(
            [_bezier([bottom, *low, side], u), _bezier([side, *up, top], u)[1:]]
        )
        return np.concatenate([right, right[-2:0:-1] * np.array([-1, 1])])
    elif kind > 2:
        note("cross-sections with an airfoil or a free shape; read as ellipses")
    return half * np.stack([cos, sin], axis=1)


##### Reading


def _get_parameters(xml: ET.Element, path: str) -> dict[str, float]:
    return {
        p.tag: float(p.get("Value", "nan"))
        for p in xml.iterfind(path)
        if "nan" not in p.get("Value", "nan")
    }


def _get_transformation(geom: dict, infix: str = "") -> np.ndarray:
    """Return the matrix (4, 4) that brings a part to its place in the airplane, or in the axes of its parent."""
    T = np.eye(4)
    angles = [geom[f"{axis}_{infix}Rotation"] for axis in "XYZ"]
    T[:3, :3] = Rotation.from_euler("XYZ", angles, degrees=True).as_matrix()
    T[:3, 3] = [geom[f"{axis}_{infix}Location"] for axis in "XYZ"]
    return T


def _get_copies(parts: list[dict]) -> list[np.ndarray]:
    """
    Return the transformations (4, 4) of all copies that the symmetry of a part makes.

    `parts` has the parameters of the part, of its parent, of the parent of that, and so on.
    """
    geom = parts[0]
    origin = np.eye(4)
    ancestor = int(geom.get("Sym_Ancestor", 1))  # 1 is the part itself
    if 0 < ancestor <= len(parts):
        about = parts[ancestor - 1]
        origin = _get_transformation(about)
        if geom.get("Sym_Ancestor_Origin_Flag", 1):  # What that one is attached to
            origin = origin @ np.linalg.inv(_get_transformation(about, "Rel_"))

    copies = [np.eye(4)]
    for bit, axis in ((1, 2), (2, 1), (4, 0)):  # The XY, XZ and YZ planes
        if int(geom.get("Sym_Planar_Flag", 0)) & bit:
            mirror = np.eye(4)
            mirror[axis, axis] = -1
            copies = copies + [mirror @ copy for copy in copies]
    axis = {8: "x", 16: "y", 32: "z"}.get(int(geom.get("Sym_Axial_Flag", 0)))
    if axis is not None:
        n = int(geom["Sym_Rot_N"])
        turns = [np.eye(4) for _ in range(n)]
        for i in range(n):
            turns[i][:3, :3] = Rotation.from_euler(axis, 2 * np.pi * i / n).as_matrix()
        copies = [turn @ copy for turn in turns for copy in copies]
    from_origin = np.linalg.inv(origin) @ _get_transformation(geom)
    return [origin @ copy @ from_origin for copy in copies]


def _apply(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ T[:3, :3].T + T[:3, 3]


def _read_wing(geom: dict, sections: list, note: Callable) -> tuple[np.ndarray, list]:
    """
    Return the airfoils of a wing, and three points for each, in the axes of the part.

    These are the leading edge, the trailing edge, and a point above the leading edge; shape (n, 3, 3).
    """
    dihedrals = np.array([0.0] + [section["Dihedral"] for section, *_ in sections[1:]])
    twists = np.array([section["Twist"] for section, *_ in sections])
    if geom.get("RelativeDihedralFlag"):
        dihedrals = np.cumsum(dihedrals)
    if geom.get("RelativeTwistFlag"):
        twists = np.cumsum(twists)

    xyz_le = np.zeros(3)
    points, airfoils = [], []
    for i, (section, curve, kind, xml) in enumerate(sections):
        chord, before = section["Tip_Chord"], dihedrals[i]
        after = dihedrals[min(i + 1, len(sections) - 1)]
        if i > 0:
            span, taper = section["Span"], sections[i - 1][0]["Tip_Chord"] - chord
            sweep = span * np.tand(section["Sweep"]) + section["Sweep_Location"] * taper
            xyz_le = xyz_le + np.array([sweep, span * np.cosd(before), span * np.sind(before)])  # fmt: skip

        ### The airfoil rolls with the dihedral, or stays upright. Then, it twists.
        roll = 0
        if section.get("RotateMatchDideralFlag") or geom.get("RotateAirfoilMatchDideralFlag"):  # fmt: skip
            roll = after if i == 0 else (before + after) / 2
        elif geom.get("TwistAllInXZPlaneFlag") or section.get("TwistInXZPlaneFlag"):
            before = 0
        axis = np.array([0, np.cosd(before), np.sind(before)])
        rotation = Rotation.from_rotvec(np.radians(twists[i]) * axis)
        rotation = rotation * Rotation.from_euler("x", roll, degrees=True)
        x_twist = np.array([section["Twist_Location"], 0, 0])
        shift = np.array([curve.get("DeltaX", 0), 0, curve.get("DeltaY", 0)]) - x_twist
        corners = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0.1]]) * curve.get("Scale", 1)
        points.append(xyz_le + chord * (x_twist + rotation.apply(corners + shift)))  # ty: ignore[missing-union-attribute]  # SciPy's stub gives `Rotation * Rotation` the NotImplemented of other types
        airfoils.append(_read_airfoil(xml, curve, kind, note))
    return np.array(points), airfoils


def _make_wing(
    name: str, points: np.ndarray, airfoils: list, symmetric: bool
) -> tuple[Wing, float]:
    """
    Make a wing from the result of `_read_wing()`.

    Also returns how far its corners are from these points, as a fraction of the longest chord.
    """
    ### Our wings go from left to right, or from bottom to top (if all y are the same, but for rounding errors)
    start, end = points[0, 0], points[-1, 0]
    axis = 1 if abs(end[1] - start[1]) > 1e-9 * np.ptp(points) else 2
    if end[axis] < start[axis]:
        points, airfoils = points[::-1], airfoils[::-1]

    vectors = points[:, 1] - points[:, 0]
    chords = np.linalg.norm(vectors, axis=1)
    wing = Wing(
        name=name,
        symmetric=symmetric,
        xsecs=[
            WingXSec(xyz_le=xyz_le, chord=chord, airfoil=airfoil)
            for xyz_le, chord, airfoil in zip(points[:, 0], chords, airfoils)
        ],
    )
    up = wing._compute_frames()[2]
    up = up / np.linalg.norm(up, axis=1, keepdims=True)
    twists = np.arctan2d(-np.sum(vectors * up, axis=1), vectors[:, 0])
    above = np.sum((points[:, 2] - points[:, 0]) * up, axis=1)
    for xsec, twist, height in zip(wing.xsecs, twists, above):
        xsec.twist_deg = twist + 0.0  # Not -0.0
        if height < 0:
            xsec.airfoil = Airfoil(
                f"{xsec.airfoil.name} (upside down)",
                xsec.airfoil._known_coordinates()[::-1] * np.array([1, -1]),
            )
    error = np.max(abs(wing._compute_points(1) - points[:, 1])) / np.max(chords)
    return wing, error


def _read_body(geom: dict, sections: list, note: Callable) -> tuple[np.ndarray, list]:
    """
    Return cross-sections of a body on OpenVSP's smooth skin, in the axes of the part.

    Each has its rightmost, lowest, leftmost and highest point, with shape (n, 4, 3), and the exponent of a superellipse
    with the same area. Between two cross-sections that the file has, we add some if the skin is not straight there.
    """
    exponents = np.geomspace(1, 50, 200)  # Below 1, the sides are hollow
    fractions = [
        FuselageXSec(width=1, height=1, shape=shape).xsec_area() for shape in exponents
    ]
    T = np.eye(4)
    sides, rotations, sizes, shapes = [], [], [], []
    for section, curve, kind, _ in sections:
        place = {f"{axis}_Rotation": section[f"{axis}Rotate"] for axis in "XYZ"}
        for axis in "XYZ":
            place[f"{axis}_Location"] = (
                section[f"{axis}Delta"]
                if "XDelta" in section
                else section[f"{axis}LocPercent"] * geom["Length"]
            )
        # In a stack, each cross-section has its place relative to the one before it
        T = (T if "XDelta" in section else np.eye(4)) @ _get_transformation(place)

        outline = _get_outline(curve, kind, note)
        sizes.append(np.ptp(outline, axis=0))
        outline = outline * curve.get("Scale", 1)
        y, z = outline.T
        extremes = [  # Of a flat side, the middle
            outline[edge >= np.max(edge) - 1e-6 * np.max(sizes[-1])]
            for edge in (y, -z, -y, z)
        ]
        points = [(np.max(e, axis=0) + np.min(e, axis=0)) / 2 for e in extremes]
        sides.append(_apply(T, np.array([[0, *point] for point in points])))
        rotations.append(T[:3, :3])

        box, area = np.prod(np.ptp(outline, axis=0)), 0
        if box > 0:
            area = np.sum(y * np.roll(z, -1) - z * np.roll(y, -1)) / 2
            shapes.append(float(np.interp(area / box, fractions, exponents)))
        else:
            shapes.append(None)
    for i, shape in enumerate(shapes):  # A point takes the shape next to it
        if shape is None:
            neighbors = [s for s in shapes[max(i - 1, 0) : i + 2] if s] + [2]
            shapes[i] = neighbors[0]

    ### Of each cross-section, the length that the "strengths" of its slopes refer to: a measured rule
    sides, sizes = np.array(sides), np.array(sizes)
    distances = np.linalg.norm(np.diff(np.mean(sides, axis=1), axis=0), axis=1)
    gaps = np.hypot(distances, np.max(abs(np.diff(sizes, axis=0)), axis=1) / 2)
    lengths = np.minimum(np.append(gaps, gaps[-1]), np.append(gaps[0], gaps))

    def get_conditions(i, side, end):
        """Return the position, slope and, if the user set it, curvature of the skin before ("L") or after ("R") xsec i."""
        section, name = sections[i][0], ("Right", "Bottom", "Left", "Top")[side] + end
        ahead = np.array([1, 0, 0])
        outward = np.array([[0, 1, 0], [0, 0, -1], [0, -1, 0], [0, 0, 1]])[side]
        angle = section.get(f"{name}Angle", 0)
        sin, cos = np.sind(angle), np.cosd(angle)
        slope = section.get(f"{name}Strength", 0) * (cos * ahead + sin * outward)
        conditions = [sides[i, side], lengths[i] * rotations[i] @ slope]
        if section.get(f"{name}CurveSet"):
            curvature = section[f"{name}Curve"] * (cos * outward - sin * ahead)
            conditions.append(lengths[i] * rotations[i] @ curvature)
        return conditions

    all_sides, all_shapes, is_new = [sides[0]], [shapes[0]], [False]
    for i in range(len(sections) - 1):
        u = np.linspace(0, 1, 8)[1:]
        new = np.stack(
            [
                BPoly.from_derivatives(
                    [0, 1],
                    [
                        # The first cross-section has only one kind of slopes
                        get_conditions(i, side, "R" if i else "L"),
                        get_conditions(i + 1, side, "L"),
                    ],
                )(u)
                for side in range(4)
            ],
            axis=1,
        )
        direction = sides[i + 1] - sides[i]
        off_line = np.linalg.norm(np.cross(new - sides[i], direction), axis=-1)
        if np.all(off_line <= 1e-9 * np.sum(direction**2, axis=-1)):  # Straight
            new, u = new[-1:], u[-1:]
        all_sides.extend(new)
        is_new.extend(u < 1)
        all_shapes.extend(shapes[i] + u * (shapes[i + 1] - shapes[i]))
    all_sides = np.array(all_sides)

    ### The four curves run ahead of each other. Where all run backwards, cut them with common planes.
    x = all_sides[..., 0]
    if np.all(np.diff(x, axis=0) >= 0):
        new_x = np.mean(x, axis=1)[is_new]
        for side in range(4):
            curve = all_sides[:, side].copy()
            for axis in range(3):
                all_sides[is_new, side, axis] = np.interp(
                    new_x, curve[:, 0], curve[:, axis]
                )
    return all_sides, all_shapes


def _make_fuselage(name: str, sides: np.ndarray, shapes: list) -> Fuselage:
    """Make a fuselage from the result of `_read_body()`."""
    if np.mean(sides[0, :, 0]) > np.mean(sides[-1, :, 0]):
        sides, shapes = sides[::-1], shapes[::-1]
    right, bottom, left, top = np.moveaxis(sides, 1, 0)
    normals = np.cross(right - left, top - bottom)
    areas = np.linalg.norm(normals, axis=1)
    good = np.flatnonzero(areas > 1e-9 * np.max(areas))
    xsecs = []
    for i, shape in enumerate(shapes):
        j = good[np.argmin(abs(good - i))]  # A point has the axes of the next one
        across, up = right[j] - left[j], top[j] - bottom[j]
        across, up = across / np.linalg.norm(across), up / np.linalg.norm(up)
        width, height = abs((right[i] - left[i]) @ across), abs((top[i] - bottom[i]) @ up)  # fmt: skip
        center = (right[i] + left[i]) / 2
        center = center + up * (((top[i] + bottom[i]) / 2 - center) @ up)
        normal = normals[j] / areas[j]
        # A body that is rolled about its own axis gets the direction of its height; others keep the default one
        in_plane = up - (up @ normal) * normal
        in_plane = in_plane / np.linalg.norm(in_plane)
        if abs(in_plane @ _compute_frame_from_normal(normal)[2]) < 1 - 1e-9:
            xyz_up = in_plane
        else:
            xyz_up = None
            if abs(across[2]) > abs(up[2]):  # It lies on its side
                width, height = height, width
        xsecs.append(
            FuselageXSec(
                center, normal, width=width, height=height, shape=shape, xyz_up=xyz_up
            )
        )
    return Fuselage(name=name, xsecs=xsecs)


def _make_body_of_revolution(x, y, z) -> tuple[np.ndarray, list]:
    """Return the same as `_read_body()`, for circles or ellipses with the half axes y and z."""
    o = 0 * x
    sides = [[x, y, o], [x, o, -z], [x, -y, o], [x, o, z]]
    return np.moveaxis(np.array(sides), 2, 0), [2.0] * len(x)


def read_vsp3(path: Path | str, scale: float = 1.0) -> Airplane:
    """
    Read an OpenVSP `.vsp3` file. See `asb.Airplane.from_OpenVSP()`.
    """
    path, notes = _path(path), _LostByPart()
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        raise ValueError(f"{path} is not an OpenVSP model: {e}.") from e
    if root.tag != "Vsp_Geometry":
        raise ValueError(f"{path} is not an OpenVSP model.")
    elements = root.findall("Vehicle/Geom")
    ids = [xml.findtext("ParmContainer/ID") for xml in elements]
    all_parameters = [_get_parameters(xml, "ParmContainer/*/*") for xml in elements]
    airplane = Airplane(name=path.stem, wings=[], fuselages=[], propulsors=[])

    for xml in elements:
        name = xml.findtext("ParmContainer/Name")
        try:
            _read_part(xml, elements, ids, all_parameters, airplane, notes, scale)
        except KeyError as e:
            raise ValueError(
                f"{path}: the part {name!r} has no parameter {e}, which AeroSandbox needs."
            ) from e
        except ValueError as e:
            raise ValueError(f"{path}: the part {name!r} can't be read: {e}.") from e

    notes.warn(f"read '{path}'")
    return airplane


def _read_part(xml, elements, ids, all_parameters, airplane, notes, scale) -> None:
    """Add a part of the model to the airplane. See `read_vsp3()`."""
    ### The parameters of the part, of its parent, and so on
    family, i = [], elements.index(xml)
    while i is not None:
        if i in family:
            raise ValueError("its parents form a loop")
        family.append(i)
        parent = elements[i].findtext("GeomBase/ParentID")
        i = ids.index(parent) if parent and parent in ids else None
    lineage = [all_parameters[i] for i in family]
    geom = lineage[0]
    kind = xml.findtext("GeomBase/TypeName")
    if kind == "Custom":
        kind = xml.findtext("CustomGeom/ScriptFileModule")
    name = xml.findtext("ParmContainer/Name") or kind

    def note(message, name=name):
        notes.add(message, name)

    copies = _get_copies(lineage)
    for T in copies:
        T[:3, 3] = T[:3, 3] * scale
    if xml.find("Geom/SubSurfaces/SubSurface") is not None:
        note("control surfaces and other areas on the skin; left out")

    if kind in ("Propeller", "Disk"):
        diameter = geom.get("Diameter") or _get_parameters(xml, "CustomGeom/*")["Diameter"]  # fmt: skip
        airplane.parts += [
            Propulsor(name, T[:3, 3], -T[:3, 0], radius=diameter / 2 * scale)
            for T in copies
        ]
        if kind == "Propeller" and geom.get("PropMode") != 2:  # 2 is only a disk
            note("the blades of a propeller; read as a disk")
        return
    if kind in ("Blank", "Hinge"):  # They have no shape
        return
    is_hollow = kind in ("Fuselage", "Stack") and geom.get("OrderPolicy") == 1
    if is_hollow or kind not in ("Wing", "Fuselage", "Stack", "Pod", "Ellipsoid"):
        what = "a hollow body" if is_hollow else f"a part of the kind '{kind}'"
        note(f"{what}; left out")
        return

    for message, names, limit in _LEFT_OUT:
        numbers = [p.get("Value") for tag in names.split() for p in xml.iter(tag)]
        if any(abs(float(number)) > limit for number in numbers):
            note(message)
    curve_path = "XSec/XSecCurve/ParmContainer"
    sections = [
        (
            _get_parameters(section, "ParmContainer/XSec/*"),
            _get_parameters(section, f"{curve_path}/XSecCurve/*")
            | _get_parameters(section, f"{curve_path}/UpperCoeff/*")
            | _get_parameters(section, f"{curve_path}/LowerCoeff/*"),
            int(section.findtext("XSec/XSecCurve/XSecCurve/Type")),
            section,
        )
        for section in xml.iterfind("*/XSecSurf/XSec")
    ]

    if kind == "Wing":
        points, airfoils = _read_wing(geom, sections, note)
        size = np.max(np.ptp(points[:, :2], axis=(0, 1)))

        def is_same(p, q, size=size):
            return np.allclose(p[:, :2], q[:, :2], atol=1e-6 * size * scale)

        wings = [_apply(T, points * scale) for T in copies]
        while wings:
            wing = wings.pop(0)
            wings = [w for w in wings if not is_same(w, wing)]  # A fin on itself
            mirrored = wing * np.array([1, -1, 1])
            n = len(wings)
            wings = [w for w in wings if not is_same(w, mirrored)]
            symmetric = len(wings) < n
            if symmetric and np.mean(wing[:, 0, 1]) < 0:
                wing = mirrored
            wing, error = _make_wing(name, wing, airfoils, symmetric)
            # Airfoils that OpenVSP rolls otherwise than we do with the dihedral move by up to 1.2% of a chord in
            # the public models, which is not worth a warning. A pitched fin moves them much more (17%).
            if error > 0.03:
                note(
                    "cross-sections that are not parallel to the airplane's x-axis, such as those of a pitched fin; "
                    "turned until they are"
                )
            airplane.parts.append(wing)
        return

    if kind == "Pod":  # Two cubic Bezier curves, fitted to the pods of OpenVSP 3.57.1
        u, length = np.linspace(0, 1, 15), geom["Length"]
        front = _bezier([[0, 0], [0.05, 0.95], [0.2, 1], [0.5, 1]], u)
        back = _bezier([[0.5, 1], [0.6, 1], [0.95, 0.3], [1, 0]], u)
        x, r = (np.concatenate([front, back[1:]]) * length).T
        r = r / geom["FineRatio"]
        sides, shapes = _make_body_of_revolution(x, r, r)
    elif kind == "Ellipsoid":
        a, b, c = (geom[f"{axis}_Radius"] for axis in "ABC")
        angle = np.linspace(0, np.pi, 25)
        sin = np.sin(angle)
        sides, shapes = _make_body_of_revolution(
            a * (1 - np.cos(angle)), b * sin, c * sin
        )
    else:
        sides, shapes = _read_body(geom, sections, note)
    for T in copies:
        placed = _apply(T, sides * scale)
        airplane.parts.append(_make_fuselage(name, placed, shapes))


##### Writing


class _Writer:
    """Makes the elements of a model. OpenVSP fills in the parameters that we leave out."""

    def __init__(self):
        self.ids = itertools.count()
        self.root = ET.Element("Vsp_Geometry")
        self.add(self.root, "Version", 5)
        self.vehicle = self.add(self.root, "Vehicle")
        self.add_parameters(self.vehicle, "Vehicle")

    def add(self, parent: ET.Element, tag: str, text: str | int = "") -> ET.Element:
        element = ET.SubElement(parent, tag)
        element.text = str(text)
        return element

    def new_id(self) -> str:
        """Return a name of ten letters."""
        return "".join(chr(ord("A") + int(i)) for i in f"{next(self.ids):010d}")

    def add_parameters(self, parent: ET.Element, name: str, **groups: dict) -> None:
        container = self.add(parent, "ParmContainer")
        self.add(container, "ID", self.new_id())
        self.add(container, "Name", name)
        for group, parameters in groups.items():
            group = self.add(container, group)
            for tag, value in parameters.items():
                ET.SubElement(group, tag, Value=repr(float(value)), ID=self.new_id())

    def add_part(
        self, kind: str, kind_id: int, name: str, xyz, angles=(0, 0, 0), **groups: dict
    ) -> ET.Element:
        part = self.add(self.vehicle, "Geom")
        place = {
            f"{axis}_{relative}{what}": value
            for relative in ("", "Rel_")
            for what, values in (("Location", xyz), ("Rotation", angles))
            for axis, value in zip("XYZ", values)
        }
        self.add_parameters(part, name or "Untitled", XForm=place, **groups)
        base = self.add(part, "GeomBase")
        self.add(base, "TypeName", kind)
        self.add(base, "TypeID", kind_id)
        self.add(base, "ParentID", "NONE")
        return part

    def add_cross_section(
        self, surface: ET.Element, kind: int, parameters: dict, shape: int, curve: dict
    ) -> ET.Element:
        section = self.add(surface, "XSec")
        self.add_parameters(section, "Default", XSec=parameters)
        section = self.add(section, "XSec")
        self.add(section, "Type", kind)
        self.add(section, "GroupName", "XSec")
        if (
            kind == 2
        ):  # A wing is given by the span, root chord and tip chord of its sections
            drivers = self.add(section, "DriverGroup")
            self.add(drivers, "NumVar", 8)
            self.add(drivers, "NumChoices", 3)
            self.add(drivers, "ChoiceVec", "1, 5, 6, ")
        section = self.add(section, "XSecCurve")
        self.add_parameters(section, "Default", XSecCurve=curve)
        inner = self.add(section, "XSecCurve")
        self.add(inner, "Type", shape)
        self.add(inner, "GroupName", "XSecCurve")
        return section


def _get_angles(xyz_normal: np.ndarray) -> np.ndarray:
    """Return the angles X, Y and Z [degrees] of a part or a cross-section whose x-axis has this direction."""
    frame = np.stack(_compute_frame_from_normal(xyz_normal), axis=1)
    with warnings.catch_warnings():  # Vertical directions have more than one solution
        warnings.filterwarnings("ignore", message="Gimbal lock")
        return Rotation.from_matrix(frame).as_euler("XYZ", degrees=True)


def write_vsp3(airplane: Airplane, path: Path | str) -> None:
    """
    Write an OpenVSP `.vsp3` file. See `asb.Airplane.export_OpenVSP()`.
    """
    _refuse_derivatives("OpenVSP", airplane)
    airplane = _get_numbers(airplane)
    notes, writer = _LostByPart(), _Writer()
    flat_ends = dict(CapUMinOption=1, CapUMaxOption=1)

    for wing in airplane.wings:
        wing = wing._in_file_axes("OpenVSP")
        if any(xsec.control_surfaces for xsec in wing.xsecs):
            notes.add("control surfaces; left out", wing.name)
        xyz_le = np.array([xsec.xyz_le for xsec in wing.xsecs], dtype=float)
        chords = [xsec.chord for xsec in wing.xsecs]
        dx, dy, dz = np.diff(xyz_le, axis=0, prepend=xyz_le[:1]).T
        has_span = np.hypot(dy, dz) > 0
        if not np.any(has_span):
            raise ValueError(
                f"The wing {wing.name!r} needs two cross-sections or more, which differ in y or z."
            )
        if np.any(~has_span[1:]):
            notes.add("steps in the leading edge; written with a small span", wing.name)
        # OpenVSP allows sweeps of up to 89 degrees, so a step gets a small span
        spans = np.maximum(np.hypot(dy, dz), abs(dx) / np.tand(89))
        dihedrals = np.arctan2d(dz, dy)
        # It twists the root about the y-axis of the part, so the part is turned by the first dihedral ...
        turn = dihedrals[has_span][0]
        dihedrals[0] = turn
        for i in range(1, len(dihedrals)):
            if not has_span[i]:
                dihedrals[i] = dihedrals[i - 1]
        # ... and each other airfoil about the section before it, but we halve the angle between two sections
        yg = wing._compute_frames()[1]
        cosines = yg[:, 1] * np.cosd(dihedrals) + yg[:, 2] * np.sind(dihedrals)
        twists = np.array([xsec.twist_deg for xsec in wing.xsecs], dtype=float)
        twists = np.arctan2d(np.sind(twists) / cosines, np.cosd(twists))

        part = writer.add_part(
            *("Wing", 5, wing.name, xyz_le[0], (turn, 0, 0)),
            Sym=dict(Sym_Planar_Flag=2 * wing.symmetric, Sym_Ancestor=0),
            EndCap=flat_ends,
            WingGeom=dict(RotateAirfoilMatchDideralFlag=1, CorrectAirfoilthicknessFlag=1),
        )  # fmt: skip
        surface = writer.add(writer.add(part, "WingGeom"), "XSecSurf")
        for i, xsec in enumerate(wing.xsecs):
            root_chord = chords[max(i - 1, 0)]
            curve = writer.add_cross_section(
                surface,
                2,
                dict(
                    Span=spans[i],
                    Root_Chord=root_chord,
                    Tip_Chord=chords[i],
                    # OpenVSP may take the span from these, so they must agree
                    Area=spans[i] * (root_chord + chords[i]) / 2,
                    Avg_Chord=(root_chord + chords[i]) / 2,
                    Aspect=2 * spans[i] / (root_chord + chords[i]),
                    Taper=chords[i] / root_chord,
                    Twist=twists[i],
                    Twist_Location=0,
                    Sweep=np.arctan2d(dx[i], spans[i]),
                    Sweep_Location=0,
                    Dihedral=dihedrals[i] - turn,
                    RotateMatchDideralFlag=i == 0,
                ),
                12,
                dict(Chord=chords[i], ThickChord=xsec.airfoil.max_thickness()),
            )
            airfoil = xsec.airfoil
            file = writer.add(curve, "FileAirfoil")
            writer.add(file, "AirfoilName", airfoil.name)
            for tag, side in (
                ("UpperPnts", airfoil.upper_coordinates()[::-1]),
                ("LowerPnts", airfoil.lower_coordinates()),
            ):
                points = [f"{x!r}, {y!r}, 0.0, " for x, y in side.tolist()]
                writer.add(file, tag, "".join(points))

    for fuselage in airplane.fuselages:
        xyz_c = np.array([xsec.xyz_c for xsec in fuselage.xsecs], dtype=float)
        origin = np.append(np.min(xyz_c[:, 0]), xyz_c[0, 1:])
        length = np.max(np.ptp(xyz_c, axis=0))
        if not length > 0:
            raise ValueError(
                f"The fuselage {fuselage.name!r} needs two cross-sections or more, at different places."
            )
        part = writer.add_part(
            *("Fuselage", 4, fuselage.name, origin),
            Design=dict(Length=length, OrderPolicy=2),  # Any order of x
            EndCap=flat_ends,
        )
        surface = writer.add(writer.add(part, "FuselageGeom"), "XSecSurf")
        if any(
            xsec.xyz_up is not None
            and not (np.isclose(xsec.width, xsec.height) and xsec.shape == 2)
            and abs(
                xsec.compute_frame()[2] @ _compute_frame_from_normal(xsec.xyz_normal)[2]
            )
            < 1 - 1e-9
            for xsec in fuselage.xsecs
        ):
            notes.add(
                "cross-sections that are rolled about the body's axis; written upright",
                fuselage.name,
            )
        for xsec, location in zip(fuselage.xsecs, (xyz_c - origin) / length):
            is_point = max(xsec.width, xsec.height) < 1e-6 * length
            place = {f"{a}LocPercent": x for a, x in zip("XYZ", location)}
            angles = _get_angles(xsec.xyz_normal)
            place |= {f"{a}Rotate": angle for a, angle in zip("XYZ", angles)}
            for side in ("Top", "Bottom", "Left", "Right"):  # Straight, not smooth
                place[f"{side}LRAngleEq"] = 0
                for what in ("Angle", "Strength", "Slew"):
                    place |= {f"{side}{end}{what}Set": 0 for end in "LR"}
            curve = dict(
                Super_Width=xsec.width,
                Super_Height=xsec.height,
                Super_M=xsec.shape,
                Super_N=xsec.shape,
            )
            writer.add_cross_section(
                surface, 0, place, *((0, {}) if is_point else (3, curve))
            )

    for propulsor in airplane.propulsors:
        if propulsor.length:
            notes.add("the length of a propulsor; written as a disk", propulsor.name)
        writer.add_part(
            *("Propeller", 11, propulsor.name, propulsor.xyz_c),
            _get_angles(-propulsor.xyz_normal),
            Design=dict(Diameter=2 * propulsor.radius, PropMode=2),  # A disk
        )

    ET.indent(writer.root)
    ET.ElementTree(writer.root).write(path, encoding="utf-8", xml_declaration=True)
    notes.warn(f"wrote '{path}'")
