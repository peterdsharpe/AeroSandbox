"""
Building jigs for a wing: combs that hold it on a flat building board, cut to its lower surface, and incidence gauges
that check the angle of each station on that board. `for_structure()` makes them; the ribs' own tabs down to the same
board are those of the structure (`mfg.JigTabs`).

The board is the plane z = `datum_z` of the wing's own axes, as for `mfg.JigTabs`, so that a twisted wing with dihedral
builds on a flat board, one half at a time. Every jig is a flat part in a section's plane (`Wing.section_at()`, the
wing's exact surface), leaning with the dihedral as the ribs do, the lower edge of its lower face on the board. The
jigs are parts of an airplane of their own, `Jigs.airplane`, placed where the wing is (a symmetric wing's jigs have
mirror images), so that `mfg.bill_of_materials()`, the cut files and `mfg.export_step()` see them, and the airplane's
mass does not.

Inputs are in SI units (m); the files are in mm. It takes numbers only: give it `sol(airplane)` after a solve.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Sequence

import numpy as onp

from aerosandbox.geometry.common import numbers_only

if TYPE_CHECKING:
    from aerosandbox.geometry.airplane import Airplane
    from aerosandbox.geometry.parts import Volume
    from aerosandbox.geometry.wing import Wing
    from aerosandbox.manufacturing.materials import Stock

_MARGIN = 10e-3
"""How far [m] a comb reaches ahead of the leading edge and behind the trailing edge, at their heights (judged)."""

_TOLERANCE_DEG = 0.25
"""The default tolerance of an incidence gauge [degrees] (Peter, for Feather: 1-2 degrees of build twist is
unacceptable, aim at 0.25)."""

_STOCK = "plywood, poplar, 3 mm"
"""The default stock of the jigs, of `mfg.STOCKS`: laser-cut sheet (judged)."""


@dataclass
class IncidenceGauge:
    """
    An incidence gauge: a plate that stands on the board beside a station, its top edge the lower surface of the wing's
    section there, from the leading to the trailing edge. Set against the rib (or the built wing) at that station, any
    error in its angle opens a wedge of light between them: `edge_tolerance` at the gauge's end is `tolerance_deg`.
    """

    name: str
    span_fraction: float
    """The station (see `Wing.section_at()`)."""
    angle_deg: float
    """The angle of the section's chord line to the board, in the section's plane [degrees], positive with the leading
    edge up: the wing's twist there. At a cross-section, its `twist_deg`; between two, the angle of the chord of the
    wing's ruled surface, which differs from the twist interpolated linearly (-0.76 degrees for -0.84, 42% of the way
    along a panel from 0 to -2 degrees whose chord tapers from 200 to 170 mm)."""
    length: float
    """The length of its top edge along the chord [m]."""
    tolerance_deg: float
    """The angle it checks to [degrees]."""
    edge_tolerance: float
    """The gap [m] at the end of its top edge that is `tolerance_deg`: length x tan(tolerance_deg) (0.87 mm for 0.25
    degrees over 200 mm). A gauge holds its angle to `tolerance_deg` if its top edge is cut within this, too."""
    volume: "Volume"
    """The plate, in the wing's axes (as given: `Jigs.airplane.volumes` holds it placed, with its mirror image)."""

    @property
    def label(self) -> str:
        """What the gauge says, for its drawing."""
        return (
            f"{self.name}: {self.angle_deg:+.2f} deg; a gap of {self.edge_tolerance * 1e3:.2f} mm over "
            f"{self.length * 1e3:.0f} mm is {self.tolerance_deg:g} deg"
        )


@dataclass
class Jigs:
    """The jigs of a wing (see `for_structure()`)."""

    airplane: "Airplane"
    """An airplane of the jigs only, placed where the wing is: its `volumes` are the jigs in airplane axes, with the
    mirror images of a symmetric wing's, for `mfg.bill_of_materials()`, the cut files and `mfg.export_step()`."""
    combs: list = field(default_factory=list)
    """The combs, as `Volume`s in the wing's axes (as given)."""
    gauges: list[IncidenceGauge] = field(default_factory=list)
    """The incidence gauges."""


def for_structure(
    airplane: "Airplane",
    wing: str,
    datum_z: float,
    combs_at: Sequence[float] = (),
    gauges_at: Sequence[float] = (),
    stock: "Stock | None" = None,
    tolerance_deg: float = _TOLERANCE_DEG,
    clearance: float = 0.0,
) -> Jigs:
    """
    The building jigs of a wing of an airplane: combs at stations, which hold the wing on a flat board, and incidence
    gauges, which check its angle there.

    - A comb (or cradle) at a span fraction is a plate in the plane of the section there (`Wing.section_at()`), cut to
      the section's lower surface (moved down by `clearance`, mitered), 10 mm longer than the chord at each end, at the
      leading and trailing edges' heights, and down to the board. A comb at 0 or 1 moves in by half its thickness, as a
      rib does, so that its face lies on the wing's end plane. Its faces, half its thickness from that plane, are cut
      to the same line: where the wing tapers or twists, its surface there differs from the section by the slope of
      the surface along the span times half the thickness.
    - An incidence gauge at a span fraction is a plate parallel to the section there, beside it: on the root's side
      for a station below 0.5, else on the tip's (so at 0 and 1 outside the wing), its near face on the station's
      plane, or on the face of the structure's rib there (`mfg.Ribs` in the section's plane, at that station). Its top
      edge is the section's lower surface, from the leading to the trailing edge, and its foot is on the board. See
      `IncidenceGauge`. A symmetric wing's gauge at 0 stands where the other half's root rib goes: check each half's
      root before the halves are joined.

    Each jig leans with the section's plane (with the dihedral), as the ribs do: the lower edge of its lower face stands
    on the board, as the tabs of `mfg.JigTabs` do.

    Parameters
    ----------
    airplane : Airplane
        The airplane, numbers of one airplane (after a solve, `sol(airplane)`).
    wing : str
        The name of the wing, one of the airplane's.
    datum_z : float
        The board's height [m], the plane z = `datum_z` of the wing's axes (as for `mfg.JigTabs`): below the wing's
        lower surface at every station.
    combs_at : sequence of float
        The span fractions of the combs (see `Wing.section_at()`).
    gauges_at : sequence of float
        The span fractions of the incidence gauges.
    stock : Stock | None
        A sheet to cut them from. Default: 3 mm poplar plywood, `mfg.STOCKS["plywood, poplar, 3 mm"]`.
    tolerance_deg : float
        The angle that a gauge checks to [degrees]: each states the gap at its end that this is.
    clearance : float
        How far below the wing's lower surface a comb's cut lies [m], normal to it (for a covering to come, or a fit).

    Returns
    -------
    Jigs
        `airplane`, the jigs as an airplane of their own (groups "combs" and "incidence gauges"; the parts' groups
        "comb" and "incidence_gauge"), placed where the wing is; `combs` and `gauges` as given, in the wing's axes.

    Examples
    --------
    >>> jigs = mfg.jigs.for_structure(airplane, "Wing", datum_z=-0.01, combs_at=[0.1, 0.5, 0.9], gauges_at=[0, 1])
    >>> mfg.bill_of_materials(jigs.airplane)
    >>> [gauge.label for gauge in jigs.gauges]
    """
    import aerosandbox as asb
    from aerosandbox.manufacturing.materials import STOCKS
    from aerosandbox.manufacturing.wing_structure import _rotation_frame, _size

    what = "`mfg.jigs.for_structure()`"
    numbers_only([airplane, datum_z, list(combs_at), list(gauges_at), tolerance_deg, clearance], what)
    given, pose, mirror = _find(airplane.parts, wing)
    numbers_only(given, what, given._batch_shape())
    stock = STOCKS[_STOCK] if stock is None else stock
    thickness = _size(stock, "thickness")
    if not clearance >= 0:
        raise ValueError(f"`clearance` must be zero or positive, not {clearance}.")

    combs = []
    for k, f in enumerate(combs_at):
        f = float(f)
        # At an end, in the plane half its thickness inside the end's, so that its face is on the end plane (as a rib's)
        origin, axes, lower = _section(given, f, ((f <= 0) - (f >= 1)) * thickness / 2)
        cut = lower
        if clearance > 0:
            from aerosandbox.manufacturing.wing_structure import _offset

            cut = _offset(lower, onp.full(len(lower) - 1, -clearance), closed=False)
        name = f"comb {k + 1}"
        datum = _datum_line(origin, axes, datum_z, thickness, name)
        u0, u1 = float(onp.min(cut[:, 0])) - _MARGIN, float(onp.max(cut[:, 0])) + _MARGIN
        outline = [(u0, datum(u0)), (u1, datum(u1)), (u1, cut[-1, 1]), *cut[::-1], (u0, cut[0, 1])]
        _above(cut, datum, name, f)
        combs.append(_plate(name, "comb", outline, origin, axes, stock))

    gauges = []
    for k, f in enumerate(gauges_at):
        f = float(f)
        origin, axes, lower = _section(given, f)
        side = -1.0 if f < 0.5 else 1.0
        offset = side * (thickness / 2 + _rib_half_thickness(given, f))
        origin = origin + offset * axes[:, 1]  # Parallel to the section: its (u, v) are the section's
        name = f"incidence gauge {k + 1}"
        datum = _datum_line(origin, axes, datum_z, thickness, name)
        u0, u1 = float(lower[0, 0]), float(lower[-1, 0])
        outline = [(u0, datum(u0)), (u1, datum(u1)), *lower[::-1]]
        _above(lower, datum, name, f)
        length = u1 - u0
        gauges.append(IncidenceGauge(
            name=name,
            span_fraction=f,
            angle_deg=float(onp.degrees(onp.arctan2(-axes[2, 0], axes[2, 2]))) + 0.0,  # Not -0.0
            length=length,
            tolerance_deg=float(tolerance_deg),
            edge_tolerance=float(length * onp.tan(onp.radians(tolerance_deg))),
            volume=_plate(name, "incidence_gauge", outline, origin, axes, stock),
        ))  # fmt: skip

    frame = None if pose is None else _rotation_frame(pose.xyz, onp.eye(3) if pose.axes is None else pose.axes)
    groups = [
        asb.Group(name=name, frame=frame, symmetric=mirror, parts=parts)
        for name, parts in (("combs", combs), ("incidence gauges", [g.volume for g in gauges]))
        if parts
    ]
    return Jigs(airplane=asb.Airplane(name=f"{airplane.name} jigs", parts=groups), combs=combs, gauges=gauges)


def _find(parts, name: str) -> tuple:
    """The wing of this name in a tree as given, where it sits in airplane axes (a pose, or None), and whether it has a
    mirror image: as `aerosandbox.geometry.parts._place()` places it."""
    from aerosandbox.geometry.parts import _compose
    from aerosandbox.geometry.wing import Wing

    found = []

    def visit(parts, parent, pose, mirror):
        for part in parts:
            here = pose if getattr(part, "frame", None) is None else _compose(pose, part.frame._pose(parent))
            symmetric = getattr(part, "symmetric", None)
            mirrored = mirror if symmetric is None else bool(symmetric)
            if isinstance(part, Wing) and part.name == name:
                found.append((part, here, mirrored))
            visit(getattr(part, "parts", ()), part, here, mirrored)

    visit(parts, None, None, False)
    if len(found) != 1:
        raise ValueError(f"The airplane must have one wing named {name!r}, but has {len(found)}.")
    return found[0]


def _section(wing: "Wing", span_fraction: float, shift: float = 0.0) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    """The section's origin (3,) and axes (columns: along the chord, normal to its plane, up), and its lower side (n, 2)
    from the leading edge (its origin) to the trailing edge, in its plane (u, v); with `shift`, in the plane that far
    along its normal (toward the tip)."""
    polygon, frame = wing.section_at(span_fraction)
    pose = frame._pose(None)
    if shift:
        normal = onp.asarray(pose.axes, dtype=float)[:, 1] if pose.axes is not None else onp.array([0.0, 1.0, 0.0])
        polygon, frame = wing.section_at(plane=(onp.asarray(pose.xyz, dtype=float) + shift * normal, normal))
        pose = frame._pose(None)
    origin = onp.asarray(pose.xyz, dtype=float)
    axes = onp.eye(3) if pose.axes is None else onp.asarray(pose.axes, dtype=float)
    points = onp.asarray(polygon.coordinates, dtype=float)
    leading = int(onp.argmin(onp.linalg.norm(points, axis=1)))  # The origin, exactly
    return origin, axes, points[leading:]


def _datum_line(origin, axes, datum_z: float, thickness: float, name: str):
    """v(u) of the board's line in a plate's plane (through `origin`, with the section's `axes`): its mid-plane meets
    the board half its thickness x the lean up, so that the lower edge of its lower face is on the board."""
    a20, a22 = axes[2, 0], axes[2, 2]
    if abs(a22) < 1e-9:
        raise ValueError(f"The {name} stands square to the board: its section's plane holds no line of the board.")
    lift = thickness / 2 * abs(axes[2, 1])
    return lambda u: float((datum_z + lift - origin[2] - a20 * u) / a22)


def _above(cut, datum, name: str, span_fraction: float) -> None:
    """Raise an error unless the cut lies above the board everywhere."""
    if any(v <= datum(u) for u, v in cut):
        raise ValueError(
            f"The board (`datum_z`) reaches the wing's lower surface at the {name}, at the span fraction "
            f"{span_fraction:g}: give a lower `datum_z`."
        )


def _plate(name: str, group: str, outline, origin, axes, stock) -> "Volume":
    """A flat part of this outline in a section's plane (u, v), centered on it, as a `Volume` in the wing's axes."""
    import aerosandbox as asb
    from aerosandbox.manufacturing.wing_structure import _rotation_frame

    shape = asb.Extrusion(onp.asarray(outline, dtype=float), float(stock.thickness), grain=(1.0, 0.0))
    # The extrusion's (x, y, z) are the section's (u, v, -normal), as a rib's
    turn = onp.stack([axes[:, 0], axes[:, 2], -axes[:, 1]], axis=1)
    return asb.Volume(name=name, shape=shape, stock=stock, group=group, frame=_rotation_frame(origin, turn))


def _rib_half_thickness(wing: "Wing", span_fraction: float) -> float:
    """Half the thickness of the rib of the wing's structures in the section's plane at this station, inside the wing
    (0 at 0 and 1, where a rib's face is the end plane), or 0 if there is none."""
    from aerosandbox.geometry.parts import _walk
    from aerosandbox.manufacturing.wing_structure import Ribs, WingStructure, _size

    if not 0 < span_fraction < 1:
        return 0.0
    for part in _walk(wing.parts):
        if isinstance(part, WingStructure):
            for item in part.items:
                if isinstance(item, Ribs) and isinstance(item.plane, str) and item.plane == "section":
                    if any(abs(s - span_fraction) < 1e-9 for s in item.stations):
                        return _size(item.stock, "thickness") / 2
    return 0.0
