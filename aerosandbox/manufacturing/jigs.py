"""
Building jigs for a wing on a flat building board: cradles cut to its lower surface, comb rails that hold the ribs by
their tabs, incidence gauges that check the angle of each station, and web squares that hold the shear web; rests, a
dihedral gauge and tip stands that hold the halves once their tabs are off, to join them; and a fit coupon, to cut
first. `for_structure()` makes them; the ribs' own tabs down to the same board are those of the structure
(`mfg.JigTabs`).

The board is the plane z = `datum_z` of the wing's own axes, as for `mfg.JigTabs`, so that a twisted wing with dihedral
builds on a flat board, one half at a time, and both halves stand on it as they are joined. The standing jigs are flat
parts parallel to a section's plane (`Wing.section_at()`, the wing's exact surface), leaning with the dihedral as the
ribs do, the lower edge of the lower face on the board (the dihedral gauge stands across the joint); rails and the fit
coupon lie flat on the board. The jigs are parts of an airplane of their own, `Jigs.airplane`, placed where the wing
is, so that `mfg.bill_of_materials()`, the cut files and `mfg.export_step()` see them, and the airplane's mass does
not. One set of building jigs builds both halves of a symmetric wing in turn, each flat part flipped over for the
other half (its mirror image): they are placed by the half given, once, and counted once; `both_halves=True` gives a
set for each half. The rests and tip stands, under both halves as they are joined, have mirror images.

Inputs are in SI units (m); the files are in mm. It takes numbers only: give it `sol(airplane)` after a solve.

Experimental: its names, arguments and results may change in any 5.x release.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Sequence

import numpy as onp

from aerosandbox.geometry._common import numbers_only

if TYPE_CHECKING:
    from aerosandbox.geometry.airplane import Airplane
    from aerosandbox.geometry.parts import Volume
    from aerosandbox.geometry.wing import Wing
    from aerosandbox.manufacturing.materials import Stock

_MARGIN = 10e-3
"""How far [m] a cradle reaches ahead of the leading edge and behind the trailing edge, at their heights (judged)."""

_TOLERANCE_DEG = 0.25
"""The default tolerance of an incidence gauge [degrees] (Peter, for Feather: 1-2 degrees of build twist is
unacceptable, aim at 0.25)."""

_STOCK = "plywood, poplar, 3 mm"
"""The default stock of the jigs, of `mfg.STOCKS`: laser-cut sheet (judged)."""

_FIT = 0.1e-3
"""The default fit allowance of a rail's pocket [m], over the tab's size each way (Feather's, for printed rails)."""

_RELIEF = 1e-3
"""How far [m] a gauge stays clear of the spar caps, edge strips and rails it would meet (Feather's `CLEAR`)."""

_RAIL_WALL = 3e-3
"""The wall [m] of a rail round each pocket (Feather's `RAIL_WALL`)."""

_PARALLEL = 1e-3
"""The largest angle [rad] between a rib's plane and a gauge's for the gauge to read the rib's edge (judged: the
edge seen in the gauge's plane is then off by under 1e-7 m on a 0.2 m chord)."""

_STAND = 30e-3
"""The length [m] of a tip stand along the chord (Feather's `TIP_STAND_SIZE`)."""

_SQUARE = 20e-3
"""How far [m] a web square reaches ahead of the web (Feather's `WEB_SQUARE` base, less its 10 mm notch)."""

_SLOT = 10e-3
"""The depth [m] of the fit coupon's slot, and how much longer than the rail is high its tab is (judged)."""

_ACROSS = 9
"""The planes across a standing plate's thickness whose sections it is cut under (faces included): between them, the
loft's bilinear patches sag (0.0192 mm at the test wing's dihedral break with the faces alone; see `for_structure()`)."""

_BIG = 1e3  # [m], larger than any wing, for half-planes


@dataclass(kw_only=True)
class IncidenceGauge:
    """
    An incidence gauge: a plate that stands on the board beside a station, parallel to its section, whose top edge is
    the lower edge of the structure's rib there (`reads` "rib") or else the wing's lower surface (`reads` "surface"),
    notched clear of the spar caps, the edge strips and the rails. Set against the rib (or the wing) at that station,
    any error in its angle opens a wedge of light between them: `edge_tolerance` at the gauge's end is
    `tolerance_deg`. It is used while the ribs stand on their tabs, before the lower covers go on (which hide the
    rib's edge), as the tabs: so `mfg.check()` does not measure it against covers (skins, films).

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    name: str
    span_fraction: float
    """The station (see `Wing.section_at()`)."""
    reads: Literal["rib", "surface"]
    """What its top edge is: "rib" (the lower edge of the structure's rib at the station, without its tabs) or
    "surface" (the wing's lower surface, where no rib stands parallel to it)."""
    angle_deg: float
    """The angle of the section's chord line to the board, measured in the gauge's plane (the section's) [degrees],
    positive with the leading edge up: what a builder measures there. At a cross-section this is its `twist_deg`, but
    at the root of a symmetric wing with dihedral, whose section is in the plane of symmetry: there it is
    atan(tan(twist) / cos(dihedral)) (3.09 degrees for 3 at a dihedral of 14). Between cross-sections it is the angle
    of the chord of the wing's ruled surface, which differs from the twist interpolated linearly (-0.76 degrees for
    -0.84, 42% of the way along a panel from 0 to -2 degrees whose chord tapers from 200 to 170 mm)."""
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
            f"{self.name} (reads the {self.reads}): {self.angle_deg:+.2f} deg; a gap of "
            f"{self.edge_tolerance * 1e3:.2f} mm over {self.length * 1e3:.0f} mm is {self.tolerance_deg:g} deg"
        )


@dataclass
class Jigs:
    """
    The jigs of a wing (see `for_structure()`).

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    airplane: "Airplane"
    """An airplane of the jigs only, placed where the wing is: its `volumes` are the jigs in airplane axes (the fit
    coupon first), with the mirror images of those a symmetric wing needs twice at once, for `mfg.bill_of_materials()`,
    the cut files and `mfg.export_step()`."""
    cradles: list["Volume"] = field(default_factory=list)
    """The cradles, as `Volume`s in the wing's axes (as given)."""
    rails: list["Volume"] = field(default_factory=list)
    """The comb rails, front to rear, as `Volume`s in the wing's axes (as given)."""
    gauges: list[IncidenceGauge] = field(default_factory=list)
    """The incidence gauges."""
    web_squares: list["Volume"] = field(default_factory=list)
    """The web squares, as `Volume`s in the wing's axes (as given)."""
    rests: list["Volume"] = field(default_factory=list)
    """The rests, as `Volume`s in the wing's axes (as given)."""
    joining: list["Volume"] = field(default_factory=list)
    """The dihedral gauge and the tip stand (its mirror image under the other tip), as `Volume`s in the wing's axes (as
    given), or none."""
    fit_coupon: list["Volume"] = field(default_factory=list)
    """The fit coupon and its tab, as `Volume`s in the wing's axes (as given), where there are rails."""


def for_structure(
    airplane: "Airplane",
    wing: "str | Wing",
    *,
    datum_z: float | None = None,
    cradles_at: Sequence[float] | onp.ndarray = (),
    gauges_at: Sequence[float] | onp.ndarray = (),
    stock: "Stock | None" = None,
    tolerance_deg: float = _TOLERANCE_DEG,
    clearance: float = 0.0,
    fit: float = _FIT,
    rests_at: Sequence[float] | onp.ndarray = (),
    web_squares_at: Sequence[float] | onp.ndarray = (),
    joining: bool = False,
    both_halves: bool = False,
) -> Jigs:
    """
    The jigs of a wing of an airplane on a flat board: to build it, cradles at stations, which hold the wing; comb rails
    under the tabs of its structure's ribs, which hold each rib; incidence gauges, which check its angle; web squares,
    which hold its shear web; and a fit coupon, to cut first. To join its halves once their tabs are off: rests, which
    hold each half at its lower surface; and a dihedral gauge and tip stands.

    - A cradle at a span fraction is a plate in the plane of the section there (`Wing.section_at()`), cut to the wing's
      lower surface at the lowest of its sections in 9 planes parallel to it across its thickness, its faces among them
      (moved down by `clearance`, mitered, in its plane), 10 mm longer than the chord at each end, at the leading and
      trailing edges' heights, and down to the board; and under the stretch of any cross-section between its faces,
      where the surface kinks (at a dihedral break, lower than at either face). The sections are `Wing.section_at()`'s,
      of the polygon loft that defines "exact" (as the ribs' and skins'): every point of its outline, every 0.5 mm,
      lies on or under that loft's section in each of those planes, to rounding; between them, where the loft's
      bilinear patches sag, it reaches in by under 0.001 mm (0.000155 mm at the test wing's dihedral break, on 33
      planes; 0.0192 mm with its faces alone). A cradle at 0 or 1 lies in the plane half its thickness inside the
      end's, so that its face is on the end plane. Cradles go between ribs: one whose plate meets a rib or a gauge is
      an error; two jigs of one kind whose plates overlap are one too.
    - A comb rail (one under each tab of the ribs of `mfg.JigTabs`, front to rear) is a strip of the sheet lying on the
      board along the span, with a pocket through it for each rib's tab: the outline of the tab's sections at the
      rail's bottom and top faces, and of the feet of a leaning rib's upper face, which stand between them (the tab
      leans with the rib's dihedral and twist), grown by `fit / 2` each way, so
      that each rib stands at its station, its place along the chord, and its lean. Its wall round the pockets is 3 mm.
      It comes in pieces that fit the stock's sheet (`sold_as`), butting end to end: each break square to the line
      between two pockets, halfway between them; their names "rail k.j". With `both_halves`, each rail ends on the
      plane of symmetry, where the other half's rail meets it: their root pockets, cut open there, are one, for both
      root ribs.
    - An incidence gauge at a span fraction is a plate parallel to the section there, beside it: on the root's side
      for a station below 0.5, else on the tip's (so at 0 and 1 outside the wing), its near face against whatever rib
      of the structure stands at the station (whatever its plane), or on the station's plane. Its top edge is that
      rib's lower edge (without its tabs), where a rib stands parallel to the section, else the section's lower
      surface (see `IncidenceGauge.reads`), from the rib's (or the section's) front to its end; notched 1 mm clear of
      the lower spar caps, the leading- and trailing-edge stock and the rails; its foot on the board. A symmetric
      wing's gauge at 0 stands where the other half's root rib goes (check each half's root before the halves are
      joined), but with `both_halves`, where that rib and the other half's rails stand: there, on the tip's side. Use it while the ribs stand on their tabs, before the lower covers go on: they hide the rib's edge.
    - A web square at a span fraction is a plate in the section's plane, whose aft edge is the shear web's front face
      there: the front of the slot that a rib of its thickness would have for the web, so that it touches the web
      where that meets either of its faces, and is clear of it between (to 0.005 mm, as a rib's slot). From the board
      up to 1 mm under the upper cap's inner face; 20 mm long ahead of the web, 1 mm under the upper surface, and
      notched 1 mm clear of the lower cap, the edge strips and the rails: set against the web, it holds it at its angle
      to the board while its glue dries.
    - The fit coupon, to cut first, from the jigs' sheet: a pocket as a rail's for an upright tab (the tab's width and
      the rib sheet's thickness, each `fit` over) and a slot as wide as the sheet is thick, 10 mm deep, open at its
      edge; with a tab of the rib sheet to try in the pocket, and a scrap of the jigs' sheet in the slot. The sizes are
      nominal, as all the outlines (offset them for the cutter's kerf): the play each shows is the kerf plus the fit.
    - A rest at a span fraction holds a half once its tabs are off (for covering and joining): a cradle without the
      rails' notches. Rests have mirror images, under both halves as they are joined.
    - With `joining`: a dihedral gauge, a plate standing on the board across the joint, in the plane x = x0 of the
      wing's axes at the first spar cap's x/c of the root chord (30% without caps), whose top edge is the lower
      surface there (moved down by `clearance`), out to the first rib after the root (or 10% of the span) each side:
      its points at 5 sections each side, straight between them, the lower of its two faces' lines: on the polygon
      loft's sections at those 5, and within 0.00001 mm of them at the sections between (0.000009 mm on the guide's
      glider), where the loft's lower surface along x = x0 is straight to that. Set across the joint, it holds the
      halves at their dihedral as they are glued. And a tip stand under each tip: a rest 30 mm long along the chord, centered at the same x/c, in the last rib bay's middle, which
      raises the tip by the dihedral.

    Each plate in a section's plane leans with it (with the dihedral), as the ribs do: the lower edge of its lower face
    stands on the board, as the tabs of `mfg.JigTabs` do. Rests, tip stands and web squares go between ribs, as
    cradles.

    One set of the building jigs (cradles, rails, gauges, web squares) builds both halves of a symmetric wing in turn,
    each flipped over for the other half: they are placed once, by the half given, and `mfg.bill_of_materials()`
    counts them once. For a set for each half, to build both at once on one board, give `both_halves=True`: they have
    mirror images, and are counted twice.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    airplane : Airplane
        The airplane, numbers of one airplane (after a solve, `sol(airplane)`).
    wing : str | Wing
        The wing, one of the airplane's, or its name.
    datum_z : float | None
        The board's height [m], the plane z = `datum_z` of the wing's axes (as for `mfg.JigTabs`): below the wing's
        lower surface at every station. Default: that of the structure's tabs, which it must equal if given (one
        board for all); needed for a wing without tabs.
    cradles_at : sequence of float
        The span fractions of the cradles (see `Wing.section_at()`).
    gauges_at : sequence of float
        The span fractions of the incidence gauges.
    stock : Stock | None
        A sheet to cut them from. Default: 3 mm poplar plywood, `mfg.STOCKS["plywood, poplar, 3 mm"]`.
    tolerance_deg : float
        The angle that a gauge checks to [degrees]: each states the gap at its end that this is.
    clearance : float
        How far below the wing's lower surface a cradle's cut lies [m], normal to it (for a covering to come, or a fit).
    fit : float
        A rail's pocket over the tab's size, each way [m] (0.1 mm by default, for printed rails, as Feather's; cut the
        fit coupon first to choose it for your printer or cutter and sheet).
    rests_at : sequence of float
        The span fractions of the rests.
    web_squares_at : sequence of float
        The span fractions of the web squares (for a structure with a `mfg.ShearWeb`).
    joining : bool
        Whether to make the dihedral gauge and the tip stands, for a symmetric wing.
    both_halves : bool
        For a symmetric wing: a set of the building jigs for each half, to build both at once; else one, for each half
        in turn.

    Returns
    -------
    Jigs
        `airplane`, the jigs as an airplane of their own (groups "fit coupon", "cradles", "rails", "incidence
        gauges", "web squares", "rests", "dihedral gauge" and "tip stands"; the parts' groups "fit_coupon", "cradle",
        "rail", "incidence_gauge", "web_square", "rest", "dihedral_gauge" and "tip_stand"), placed where the wing is;
        the parts as given, in the wing's axes.

    Examples
    --------
    >>> balsa = mfg.STOCKS["balsa sheet 1/16 in, medium"]
    >>> wing = asb.Wing(name="Wing", symmetric=True, xsecs=[
    ...     asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=asb.Airfoil("naca2412")),
    ...     asb.WingXSec(xyz_le=[0.02, 0.5, 0.03], chord=0.15, twist_deg=-2, airfoil=asb.Airfoil("naca2412")),
    ... ], parts=[mfg.WingStructure(items=[mfg.Ribs(stations=np.linspace(0, 1, 6), stock=balsa, tabs=mfg.JigTabs(-0.03))])])
    >>> jigs = mfg.jigs.for_structure(asb.Airplane(parts=[wing]), "Wing", cradles_at=[0.1, 0.5], gauges_at=[0, 1],
    ...                               rests_at=[0.3], joining=True)
    >>> mfg.bill_of_materials(jigs.airplane)
    >>> [gauge.label for gauge in jigs.gauges]
    """
    import shapely

    import aerosandbox as asb
    from aerosandbox.manufacturing.materials import STOCKS
    from aerosandbox.manufacturing.wing_structure import _rotation_frame, _size

    what = "`mfg.jigs.for_structure()`"
    stations = [list(cradles_at), list(gauges_at), list(rests_at), list(web_squares_at)]
    numbers_only([airplane, datum_z, *stations, tolerance_deg, clearance, fit], what)
    given, pose, mirror = _find(airplane.parts, wing)
    numbers_only(given, what, given._batch_shape())
    datum_z = _board(given, datum_z)
    stock = STOCKS[_STOCK] if stock is None else stock
    thickness = _size(stock, "thickness")
    if not clearance >= 0 or not fit >= 0:
        raise ValueError(f"`clearance` and `fit` must be zero or positive, not {clearance} and {fit}.")
    if (both_halves or joining) and not mirror:
        raise ValueError("`both_halves` and `joining` are for a symmetric wing, whose halves are built and joined.")
    if (both_halves or joining) and not _symmetric_about_y(pose):
        raise ValueError("For `both_halves` and `joining`, the wing's frame must keep its plane of symmetry on y = 0 of its "
                         "axes (no turn, no move along y).")  # fmt: skip
    structure = _Ribs(given)
    ribs = structure.plates
    side = shapely.box(-_BIG, 0.0, _BIG, _BIG) if both_halves else None
    rails = _rails(structure, datum_z, thickness, fit, stock, side)

    gauges = []
    for k, f in enumerate(gauges_at):
        outboard = both_halves and f <= 0  # Where the other half's root rib and rails stand on the root's side
        gauges.append(_gauge(given, structure, rails, float(f), k, datum_z, thickness, stock, tolerance_deg, outboard))

    def standing(name, group, f, others, chord=None, notched=True):  # A plate that holds the wing at its lower surface
        return _cradle(given, f, name, group, [*ribs, *others], datum_z, thickness, stock, clearance,
                       rails if notched else [], chord)  # fmt: skip

    gauge_plates = [g.volume for g in gauges]
    cradles = [standing(f"cradle {k + 1}", "cradle", float(f), gauge_plates) for k, f in enumerate(cradles_at)]
    web_squares = [
        _web_square(given, structure, rails, float(f), f"web square {k + 1}", [*ribs, *gauge_plates, *cradles],
                    datum_z, thickness, stock)
        for k, f in enumerate(web_squares_at)
    ]  # fmt: skip
    # Once the tabs are off, the rails go: rests and tip stands are not notched over them
    rests = [standing(f"rest {k + 1}", "rest", float(f), [], notched=False) for k, f in enumerate(rests_at)]
    for kind in (cradles, gauge_plates, web_squares, rests):  # Two of one kind may not overlap
        for k, plate in enumerate(kind):
            _apart(plate, kind[:k])
    joints = []
    if joining:
        joints.append(_dihedral_gauge(given, structure, datum_z, thickness, stock, clearance))
        last = _rib_stations(given)[-2:]
        f = float(onp.mean(last)) if len(last) == 2 else 0.95  # The last bay's middle; without ribs, judged
        joints.append(standing("tip stand", "tip_stand", f, [], _joint_chord(given, structure, f), notched=False))
    coupon = _fit_coupon(given, structure, datum_z, stock, fit) if rails else []

    frame = None if pose is None else _rotation_frame(pose.xyz, onp.eye(3) if pose.axes is None else pose.axes)
    sets = mirror and both_halves  # The building jigs: one set builds each half in turn, flipped over for the other
    groups = [
        asb.Group(name=name, frame=frame, symmetric=symmetric, parts=parts)
        for name, parts, symmetric in (
            ("fit coupon", coupon, False),
            ("cradles", cradles, sets),
            ("rails", rails, sets),
            ("incidence gauges", gauge_plates, sets),
            ("web squares", web_squares, sets),
            ("rests", rests, mirror),  # Under both halves, as they are joined
            ("dihedral gauge", joints[:1], False),  # Across the joint
            ("tip stands", joints[1:], mirror),  # One under each tip
        )
        if parts
    ]
    airplane_of_jigs = asb.Airplane(name=f"{airplane.name} jigs", parts=groups)
    return Jigs(airplane=airplane_of_jigs, cradles=cradles, rails=rails, gauges=gauges, rests=rests,
                joining=joints, web_squares=web_squares, fit_coupon=coupon)  # fmt: skip


def _symmetric_about_y(pose) -> bool:
    """Whether a wing placed so (a pose, or None) has its plane of symmetry, the airplane's y = 0, on y = 0 of its axes."""
    if pose is None:
        return True
    axes = onp.eye(3) if pose.axes is None else onp.asarray(pose.axes, dtype=float)
    return abs(float(onp.asarray(pose.xyz, dtype=float)[1])) < 1e-12 and onp.allclose(axes[1], [0, 1, 0], rtol=0, atol=1e-12)


def _rib_stations(wing: "Wing") -> list[float]:
    """The span fractions of the ribs of a wing's structures, in order."""
    from aerosandbox.geometry.parts import _walk
    from aerosandbox.manufacturing.wing_structure import Ribs, WingStructure

    return sorted({
        f
        for part in _walk(wing.parts)
        if isinstance(part, WingStructure)
        for i in part.items
        if isinstance(i, Ribs)
        for f in i.stations
    })  # fmt: skip


def _apart(plate: "Volume", others) -> None:
    """Raise if a jig's plate (in the wing's axes) overlaps any of `others`, the earlier ones of its kind."""
    frame = plate.frame
    assert frame is not None  # A jig's plate is placed in the wing's axes
    pose = frame._pose(None)
    normal = (onp.eye(3) if pose.axes is None else onp.asarray(pose.axes, dtype=float))[:, 2]
    half = plate.shape.thickness / 2
    for other in others:
        low, high = _across(other, onp.asarray(pose.xyz, dtype=float), normal)
        if low < half - 1e-12 and high > -half + 1e-12:
            raise ValueError(f"The {plate.name} overlaps the {other.name}: give each its own station.")


def _meets(name: str, f: float, origin, axes, thickness: float, others) -> None:
    """Raise if a plate of this thickness centered on the plane (origin, axes) at `f` meets any of `others`."""
    for other in others:
        low, high = _across(other, origin, axes[:, 1])
        if low < thickness / 2 - 1e-12 and high > -thickness / 2 + 1e-12:
            kind = "a rib" if isinstance(other, _Plate) else f"the {other.name}"
            raise ValueError(f"The {name}, at the span fraction {f:g}, meets {kind} there: put it between ribs.")


def _joint_xc(structure: _Ribs) -> float:
    """Where along the chord (x/c) the joining jigs hold the wing: at the first spar cap, else at 30% (judged)."""
    caps = [cap for build in structure.builds for cap in build.caps]
    return float(caps[0].x_over_c) if caps else 0.3


def _joint_chord(wing, structure: _Ribs, f: float) -> tuple[float, float]:
    """The stretch (u0, u1) of the section at `f` that a tip stand holds: `_STAND` long, centered at `_joint_xc()`."""
    _, _, lower = _section(wing, f)
    chord = float(lower[-1, 0])
    middle = _joint_xc(structure) * chord
    return max(middle - _STAND / 2, 0.0), min(middle + _STAND / 2, chord)


def _dihedral_gauge(wing, structure: _Ribs, datum_z, thickness, stock, clearance) -> "Volume":
    """
    The dihedral gauge: a plate standing on the board across the joint, in the plane x = x0 (at `_joint_xc()` of the
    root's chord), whose top edge is the wing's lower surface there, moved down by `clearance`, out to the first rib
    after the root (or 10% of the span) on each side: below the lines at its faces' x (x0 -+ half its thickness), and at
    the x of each of the sections' points between them, each through its points at that x of 5 sections, each on its
    section's polygon, the other half's their mirror image, straight between them.
    """
    import shapely

    from aerosandbox.manufacturing.wing_structure import _offset

    origin, axes, lower = _section(wing, 0.0)
    u = _joint_xc(structure) * float(lower[-1, 0])
    x0 = float((origin + u * axes[:, 0] + onp.interp(u, lower[:, 0], lower[:, 1]) * axes[:, 2])[0])
    end = next((f for f in _rib_stations(wing) if f > 1e-9), 0.1)
    sections = [_section(wing, float(f)) for f in onp.linspace(0.0, end, 5)]
    body = None
    # Its faces, and between them the x of each of the sections' points: the lowest of each section is at one of them
    xs = [x0 - thickness / 2, x0 + thickness / 2]
    for origin, axes, lower in sections:
        along = (origin + lower[:, :1] * axes[:, 0] + lower[:, 1:] * axes[:, 2])[:, 0]
        xs += [float(p) for p in along[onp.abs(along - x0) < thickness / 2]]
    for x in xs:
        top = []
        for origin, axes, lower in sections:
            xyz = origin + lower[:, :1] * axes[:, 0] + lower[:, 1:] * axes[:, 2]
            i = int(onp.flatnonzero((xyz[:-1, 0] - x) * (xyz[1:, 0] - x) <= 0)[0])
            s = (x - xyz[i, 0]) / (xyz[i + 1, 0] - xyz[i, 0])
            top.append((xyz[i] + s * (xyz[i + 1] - xyz[i]))[1:])  # (y, z)
        top = onp.array(top)
        top = onp.concatenate([top[:0:-1] * [-1, 1], top])  # The other half's, its mirror image
        if clearance > 0:
            top = _offset(top, onp.full(len(top) - 1, -clearance), closed=False)  # Down: right of the line, along +y
        if onp.any(top[:, 1] <= datum_z):
            raise ValueError(_too_high("dihedral gauge", 0.0))
        under = shapely.Polygon([(top[0, 0], datum_z), (top[-1, 0], datum_z), *top[::-1]])
        body = under if body is None else body.intersection(under)
    outline = _rings(max(getattr(body, "geoms", [body]), key=lambda p: p.area))[0]
    axes = onp.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # (u, normal, v): along y, -x, up
    return _plate("dihedral gauge", "dihedral_gauge", outline, onp.array([x0, 0.0, 0.0]), axes, stock)


def _web_square(wing, structure: _Ribs, rails, f, name, others, datum_z, thickness, stock) -> "Volume":
    """
    A web square: a plate in the section's plane at `f`, its aft edge the shear web's front face (the front of the slot
    that a rib of its thickness there would have for the web: where the web's front face meets either of its faces),
    from the board up to 1 mm under the upper cap, `_SQUARE` long ahead of it, 1 mm under the upper surface, and
    notched 1 mm clear of the lower cap, the edge strips and the rails.
    """
    import shapely

    from aerosandbox.manufacturing.wing_structure import _size, _thickness

    build = next((b for b in structure.builds if b.webs), None)
    if build is None:
        raise ValueError(f"The {name} needs a shear web (`mfg.ShearWeb`) in the wing's structure.")
    origin, axes, lower = _section(wing, f)
    _meets(name, f, origin, axes, thickness, others)
    st = build.station(f)
    t = _thickness(build.webs[0])
    bottom, top = (build._stack_inner(st, build.caps[0], s, f, t) for s in ("lower", "upper"))
    along = (top - bottom) / onp.linalg.norm(top - bottom)
    height = float((top - along * _RELIEF)[1])  # 1 mm under the upper cap
    datum = _datum_line(origin, axes, datum_z, thickness, name)
    u0, u1 = float(min(bottom[0], top[0])) - _SQUARE, float(max(bottom[0], top[0])) + _SQUARE
    body = shapely.Polygon([(u0, datum(u0)), (u1, datum(u1)), (u1, height), (u0, height)])
    body = body.difference(build._web_slot(st, thickness))
    body = min(getattr(body, "geoms", [body]), key=lambda p: p.bounds[0])  # Ahead of the web
    # Below the upper surface by 1 mm (the covers go on after the board), and on through the lower surface
    polygon, _ = wing.section_at(f)
    below = shapely.Polygon([*lower, (lower[-1, 0], -_BIG), (lower[0, 0], -_BIG)]).buffer(_RELIEF, join_style="mitre")
    inside = shapely.Polygon(onp.asarray(polygon.coordinates, dtype=float)).buffer(-_RELIEF, join_style="mitre")
    body = _clear_of(body.intersection(shapely.union(below, inside)), structure.obstacles(f), rails, origin,
                     axes, datum_z)  # fmt: skip
    pieces = [p for p in getattr(body, "geoms", [body]) if p.geom_type == "Polygon" and p.area > 0]
    if not pieces or any(v <= datum(u) for u, v in lower):
        raise ValueError(_too_high(name, f))
    return _plate(name, "web_square", _rings(max(pieces, key=lambda p: p.area))[0], origin, axes, stock)


def _fit_coupon(wing, structure: _Ribs, datum_z, stock, fit) -> list:
    """
    The fit coupon, lying on the board ahead of the root: a plate of the jigs' sheet with a pocket of a rail's kind for
    an upright tab (the tab's width and the rib sheet's thickness, each `fit` over) and a slot as wide as the sheet is
    thick, 10 mm deep, open at its edge; and a tab of the rib sheet to try in the pocket (as wide as a tab, 10 mm
    longer than the rail is high).
    """
    import shapely

    import aerosandbox as asb
    from aerosandbox.geometry.parts import _walk
    from aerosandbox.manufacturing.wing_structure import Ribs, WingStructure, _size

    ribs = next(
        i for part in _walk(wing.parts) if isinstance(part, WingStructure) for i in part.items
        if isinstance(i, Ribs) and i.tabs is not None
    )  # fmt: skip
    w, s = _RAIL_WALL, _size(stock, "thickness")
    tab, sheet = float(ribs.tabs.width), _size(ribs.stock, "thickness")
    length, width = tab + fit, sheet + fit  # The pocket
    size = (3 * w + length + s, max(2 * w + width, _SLOT + w))
    origin, _, _ = _section(wing, 0.0)
    x, y = float(origin[0]) - 2 * _MARGIN - size[0] - tab - 5e-3, float(origin[1]) + 5e-3  # Clear of the cradles
    plate = shapely.box(x, y, x + size[0], y + size[1]).difference(
        shapely.box(x + 2 * w + length, y - 1e-3, x + 2 * w + length + s, y + _SLOT)  # The slot, open at the edge
    )
    pocket = shapely.box(x + w, y + (size[1] - width) / 2, x + w + length, y + (size[1] + width) / 2)
    coupon = asb.Volume(name="fit coupon", stock=stock, group="fit_coupon", frame=asb.Frame(xyz=(0, 0, datum_z + s / 2)),
                        shape=asb.Extrusion(_rings(plate)[0], s, holes=[_rings(pocket)[0]], grain=(1.0, 0.0)))  # fmt: skip
    piece = shapely.box(x + size[0] + 5e-3, y, x + size[0] + 5e-3 + tab, y + s + _SLOT)
    trial = asb.Volume(name="fit coupon tab", stock=ribs.stock, group="fit_coupon",
                       frame=asb.Frame(xyz=(0, 0, datum_z + sheet / 2)),
                       shape=asb.Extrusion(_rings(piece)[0], sheet, grain=(0.0, 1.0)))  # fmt: skip
    return [coupon, trial]


def _cradle(wing, f, name, group, others, datum_z, thickness, stock, clearance, rails, chord=None) -> "Volume":
    """
    A plate in the section's plane at `f` (at an end, half its thickness inside), cut to the wing's lower surface (moved
    down by `clearance`) at the lower of its two faces' sections (in planes parallel to it, seen in its plane), from
    10 mm ahead of the leading edge to 10 mm behind the trailing edge (or over `chord`, (u0, u1) of the section's), at
    their heights, down to the board, notched over the rails; one that meets any of `others` raises.
    """
    import shapely

    from aerosandbox.manufacturing.wing_structure import _offset

    # At an end, in the plane half its thickness inside the end's, so that its face is on the end plane (as a rib's)
    shift = ((f <= 0) - (f >= 1)) * thickness / 2
    origin, axes, lower = _section(wing, f, shift)
    _meets(name, f, origin, axes, thickness, others)
    datum = _datum_line(origin, axes, datum_z, thickness, name)
    below = []  # Under the sections in 9 planes across it, its faces among them, and on at their ends' heights
    for w in onp.linspace(-0.5, 0.5, _ACROSS) * thickness:  # Between, the loft's bilinear patches sag below the faces'
        at_end = (f <= 0 and w <= -thickness / 2) or (f >= 1 and w >= thickness / 2)  # A face on the end plane
        o, a, face = _section(wing, f) if at_end else _section(wing, f, shift + w)
        cut = (((o + face[:, :1] * a[:, 0] + face[:, 1:] * a[:, 2]) - origin) @ axes)[:, [0, 2]]
        if clearance > 0:
            cut = _offset(cut, onp.full(len(cut) - 1, -clearance), closed=False)
        if any(v <= datum(u) for u, v in cut):
            raise ValueError(_too_high(name, f))
        below.append(shapely.Polygon([(-_BIG, cut[0, 1]), *cut, (_BIG, cut[-1, 1]), (_BIG, -_BIG), (-_BIG, -_BIG)]))
    if chord is None:
        u0, u1 = float(onp.min(lower[:, 0])) - _MARGIN - clearance, float(onp.max(lower[:, 0])) + _MARGIN + clearance
    else:  # Over a stretch of the chord
        u0, u1 = chord
    body = shapely.Polygon([(u0, datum(u0)), (u1, datum(u1)), (u1, _BIG), (u0, _BIG)])
    for region in below:
        body = body.intersection(region)
    # Under a cross-section between its faces, too: there the surface kinks, and may be lower than at either face
    spans = onp.asarray(wing.span(per_section=True), dtype=float).ravel()
    for g in (onp.cumsum(spans) / onp.sum(spans))[:-1]:
        o, a, kink = _section(wing, float(g))
        xyz = o + kink[:, :1] * a[:, 0] + kink[:, 1:] * a[:, 2]
        inside = onp.abs((xyz - origin) @ axes[:, 1]) <= thickness / 2
        if not onp.any(inside):
            continue
        uv = ((xyz - origin) @ axes)[:, [0, 2]]
        if clearance > 0:
            uv = _offset(uv, onp.full(len(uv) - 1, -clearance), closed=False)
        for run in onp.split(onp.arange(len(uv)), onp.flatnonzero(onp.diff(inside.astype(int))) + 1):
            if inside[run[0]] and len(run) > 1:  # Each stretch of it between the faces: nothing above it
                piece = uv[run]
                above = shapely.Polygon([*piece, (piece[-1, 0], _BIG), (piece[0, 0], _BIG)])
                body = body.difference(shapely.make_valid(above))
    if rails:  # Notched over them
        body = _clear_of(body, [], rails, origin, axes, datum_z)
    outline = _rings(max(getattr(body, "geoms", [body]), key=lambda p: p.area))[0]
    return _plate(name, group, outline, origin, axes, stock)


def _too_high(name: str, span_fraction: float) -> str:
    return (
        f"The board (`datum_z`) reaches the wing's lower surface at the {name}, at the span fraction "
        f"{span_fraction:g}: give a lower `datum_z`."
    )


def _find(parts, wing: "str | Wing") -> tuple:
    """The wing, or the wing of this name, in a tree as given, where it sits in airplane axes (a pose, or None), and
    whether it has a mirror image: as `aerosandbox.geometry.parts._place()` places it."""
    from aerosandbox.geometry.airplane import _index_of_wing
    from aerosandbox.geometry.parts import _compose, _symmetric_as_given
    from aerosandbox.geometry.wing import Wing

    found = []

    def visit(parts, parent, pose, mirror):
        for part in parts:
            here = pose if getattr(part, "frame", None) is None else _compose(pose, part.frame._pose(parent))
            symmetric = _symmetric_as_given(part)
            mirrored = mirror if symmetric is None else bool(symmetric)
            if isinstance(part, Wing):
                found.append((part, here, mirrored))
            visit(getattr(part, "parts", ()), part, here, mirrored)

    visit(parts, None, None, False)
    return found[_index_of_wing([part for part, *_ in found], wing)]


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


def _plate(name: str, group: str, outline, origin, axes, stock, holes=()) -> "Volume":
    """A flat part of this outline in a section's plane (u, v), centered on it, as a `Volume` in the wing's axes."""
    import aerosandbox as asb
    from aerosandbox.manufacturing.wing_structure import _rotation_frame

    shape = asb.Extrusion(onp.asarray(outline, dtype=float), float(stock.thickness), holes=holes, grain=(1.0, 0.0))
    # The extrusion's (x, y, z) are the section's (u, v, -normal), as a rib's
    turn = onp.stack([axes[:, 0], axes[:, 2], -axes[:, 1]], axis=1)
    return asb.Volume(name=name, shape=shape, stock=stock, group=group, frame=_rotation_frame(origin, turn))


def _rings(polygon) -> list:
    """The outlines (n, 2) of a shapely polygon's pieces, without their holes."""
    pieces = getattr(polygon, "geoms", [polygon])
    return [onp.asarray(p.exterior.coords)[:-1] for p in pieces if p.geom_type == "Polygon" and not p.is_empty]


##### The structure's ribs, as plates in the wing's axes


class _Plate:
    """A rib of the structure (its pieces together): its plane's origin and axes (columns: u, normal, v), its thickness,
    its outline without tabs and its tabs (shapely, in its plane (u, v)), front first, with each tab's two corners on
    the board (`feet`, (2, 2) in (u, v))."""

    def __init__(self, origin, axes, thickness: float, body, tabs: list, feet: list):
        self.origin, self.axes, self.thickness = origin, axes, thickness
        self.body, self.tabs, self.feet = body, tabs, feet

    def corners(self) -> onp.ndarray:
        """Its outline's points (and its tabs'), on both faces, in the wing's axes (n, 3)."""
        uv = onp.concatenate([r for p in [self.body, *self.tabs] for r in _rings(p)])
        middle = self.origin + uv[:, :1] * self.axes[:, 0] + uv[:, 1:] * self.axes[:, 2]
        half = self.thickness / 2 * self.axes[:, 1]
        return onp.concatenate([middle - half, middle + half])


def _across(part, origin, normal) -> tuple[float, float]:
    """How far a rib (`_Plate`) or a placed-in-the-wing `Volume` reaches along `normal` from the plane at `origin`."""
    if isinstance(part, _Plate):
        points = part.corners()
    else:
        pose = part.frame._pose(None)
        turn = onp.eye(3) if pose.axes is None else onp.asarray(pose.axes, dtype=float)
        outline = part.shape.outline
        half = part.shape.thickness / 2
        local = onp.concatenate([onp.c_[outline, onp.full(len(outline), s)] for s in (-half, half)])
        points = onp.asarray(pose.xyz, dtype=float) + local @ turn.T
    w = (points - origin) @ normal
    return float(onp.min(w)), float(onp.max(w))


def _filled(geometry):
    """A shapely polygon or multi-polygon without its holes."""
    import shapely

    return shapely.union_all([shapely.Polygon(r) for r in _rings(geometry)])


class _Ribs:
    """The ribs of a wing's structures, built with and without their tabs, and the caps and edge strips at a station."""

    def __init__(self, wing: "Wing"):
        from aerosandbox.geometry.parts import _walk
        from aerosandbox.manufacturing.wing_structure import Ribs, WingStructure, _Build

        self.builds: list[Any] = []
        self.plates: list[_Plate] = []
        for part in _walk(wing.parts):
            if not isinstance(part, WingStructure):
                continue
            bare = [
                Ribs(
                    i.stations, i.stock, plane=i.plane, lightening_holes=i.lightening_holes,
                    lightening_hole_size=i.lightening_hole_size,
                )
                if isinstance(i, Ribs)
                else i
                for i in part.items
            ]
            build = _Build(WingStructure(items=bare), wing)
            self.builds.append(build)
            plain, tabbed = (self._by_plane(b.build()) for b in (build, _Build(part, wing)))
            for key, (origin, axes, thickness, body) in plain.items():
                found = []
                if key in tabbed:
                    extra = tabbed[key][3].difference(_filled(body))  # Lightening holes move with the tabs
                    pieces = [p for p in getattr(extra, "geoms", [extra]) if p.geom_type == "Polygon" and p.area > 0]
                    rings = [onp.asarray(p.exterior.coords)[:-1] for p in pieces]
                    height = lambda uv: origin[2] + uv[:, 0] * axes[2, 0] + uv[:, 1] * axes[2, 2]
                    lowest = min([float(onp.min(height(r))) for r in rings], default=0.0)
                    for piece, ring in zip(pieces, rings):  # A tab has two corners on the board; slivers have none
                        feet = ring[onp.abs(height(ring) - lowest) < 1e-9]
                        if len(feet) >= 2:
                            feet = feet[onp.argsort(feet[:, 0])]
                            found.append((piece, feet[[0, -1]]))
                    found.sort(key=lambda x: float(x[1][0, 0]))
                self.plates.append(_Plate(origin, axes, thickness, body, [p for p, _ in found], [f for _, f in found]))

    @staticmethod
    def _by_plane(groups) -> dict:
        """The rib pieces of built groups, joined by their plane: {key: (origin, axes, thickness, shapely polygon)}."""
        import shapely

        from aerosandbox.geometry.parts import Volume, _walk

        out: dict = {}
        for volume in _walk(groups):
            if not isinstance(volume, Volume) or volume.group != "rib":
                continue
            pose = volume.frame._pose(None)
            turn = onp.eye(3) if pose.axes is None else onp.asarray(pose.axes, dtype=float)
            axes = onp.stack([turn[:, 0], -turn[:, 2], turn[:, 1]], axis=1)  # (u, normal, v), as a section's
            origin = onp.asarray(pose.xyz, dtype=float)
            key = tuple(onp.round(onp.concatenate([origin, axes[:, 1]]), 9))
            piece = shapely.Polygon(volume.shape.outline, volume.shape.holes)
            if key in out:
                piece = out[key][3].union(piece)
            out[key] = (origin, axes, volume.shape.thickness, piece)
        return out

    def obstacles(self, span_fraction: float) -> list:
        """The lower spar caps' and the edge strips' sections (shapely, in the section's (u, v)) at this station."""
        import shapely

        from aerosandbox.manufacturing.wing_structure import _size

        out = []
        for build in self.builds:
            st = build.station(span_fraction)
            for cap in build.caps:
                h = cap.thickness_at(span_fraction)
                if "lower" not in build._sides(cap) or h == 0:
                    continue
                point, tangent, normal = build.on_cap(st, "lower", cap, span_fraction)
                a, b = cap._extent(span_fraction)
                corners = ((a, 0), (b, 0), (b, h), (a, h))
                out.append(shapely.Polygon([point + tangent * s + normal * t for s, t in corners]))
            for items, forward in ((build.leading, True), (build.trailing, False)):
                for item in items:
                    u, v = build._edge_center(st, item, forward)
                    w, h = _size(item.stock, "width"), _size(item.stock, "thickness")
                    out.append(shapely.box(u - w / 2, v - h / 2, u + w / 2, v + h / 2))
        return out


##### Comb rails


def _rails(structure: _Ribs, datum_z: float, thickness: float, fit: float, stock, side=None) -> list:
    """The comb rails under the ribs' tabs, front (first tab of each rib) to rear, in the wing's axes; with `side` (a
    shapely half-plane of the board), cut to it, a pocket that it cuts open at its edge."""
    import shapely

    import aerosandbox as asb

    count = max((len(p.tabs) for p in structure.plates), default=0)
    out = []
    for k in range(count):
        pockets = []
        for plate in sorted(structure.plates, key=lambda p: float(p.origin[1])):
            if len(plate.tabs) > k:
                pockets.append(_pocket(plate, plate.feet[k], datum_z, thickness).buffer(fit / 2, join_style="mitre"))
        if not pockets:
            continue
        pieces = [shapely.convex_hull(shapely.union(a, b)) for a, b in zip(pockets[:-1], pockets[1:])] or pockets
        outline = shapely.union_all(pieces).buffer(_RAIL_WALL, join_style="mitre")
        if side is not None:  # Open at the plane of symmetry, where the other half's rail meets it
            outline, inside = outline.intersection(side), side.buffer(-1e-9)
            opened = [p for p in pockets if not inside.contains(p)]
            pockets = [p for p in pockets if inside.contains(p)]
            outline = max(getattr(o := outline.difference(shapely.union_all(opened)), "geoms", [o]), key=lambda g: g.area)
        frame = asb.Frame(xyz=(0.0, 0.0, datum_z + thickness / 2))
        for j, piece in enumerate(_split(outline, pockets, stock, k)):
            shape = asb.Extrusion(
                onp.asarray(piece.exterior.coords)[:-1],
                thickness,
                holes=[onp.asarray(p.exterior.coords)[:-1] for p in pockets if piece.contains(p)],
                grain=(0.0, 1.0),
            )
            out.append(asb.Volume(name=f"rail {k + 1}.{j + 1}", shape=shape, stock=stock, group="rail", frame=frame))
    return out


def _fits(piece, sheet) -> bool:
    """Whether a piece (shapely) fits a sheet (length, width) [m], turned as it best fits (its least rectangle)."""
    import shapely

    corners = onp.asarray(shapely.minimum_rotated_rectangle(piece).exterior.coords)
    sides = sorted(float(onp.linalg.norm(corners[i + 1] - corners[i])) for i in (0, 1))
    return sides[1] <= max(sheet) + 1e-12 and sides[0] <= min(sheet) + 1e-12


def _split(outline, pockets: list, stock, k: int) -> list:
    """A rail's outline (shapely) split into pieces that fit the stock's sheet (`sold_as`), butting end to end: each
    break square to the line between two pockets' centers, halfway between them, never through a pocket."""
    import shapely

    sheet = stock.sold_as
    if not isinstance(sheet, (tuple, list)) or len(sheet) != 2 or _fits(outline, sheet):
        return [outline]
    # The half-plane before each break
    before = []
    for a, b in zip(pockets[:-1], pockets[1:]):
        p, q = (onp.asarray(g.centroid.coords[0]) for g in (a, b))
        d = (q - p) / onp.linalg.norm(q - p)
        m, n = (p + q) / 2, onp.array([-d[1], d[0]])
        before.append(shapely.Polygon([m + _BIG * n, m - _BIG * n, m - _BIG * n - _BIG * d, m + _BIG * n - _BIG * d]))

    def piece(i: int, j: int):  # From the break before pocket i to the one after pocket j
        out = outline
        if i > 0:
            out = out.difference(before[i - 1])
        if j < len(pockets) - 1:
            out = out.intersection(before[j])
        return max(getattr(out, "geoms", [out]), key=lambda g: g.area)

    out, start = [], 0
    while start < len(pockets):
        end = start
        while end + 1 < len(pockets) and _fits(piece(start, end + 1), sheet):
            end += 1
        if not _fits(piece(start, end), sheet):
            raise ValueError(
                f"A piece of rail {k + 1} round one pocket does not fit a sheet of '{stock.name}' "
                f"({sheet[0] * 1e3:g} x {sheet[1] * 1e3:g} mm): give a stock of larger sheets."
            )
        out.append(piece(start, end))
        start = end + 1
    return out


def _board(wing: "Wing", datum_z: float | None) -> float:
    """The board's height: that of the structure's tabs (`mfg.JigTabs`), which a given one must equal."""
    from aerosandbox.geometry.parts import _walk
    from aerosandbox.manufacturing.wing_structure import Ribs, WingStructure

    tabs = sorted({
        float(i.tabs.datum_z)
        for part in _walk(wing.parts)
        if isinstance(part, WingStructure)
        for i in part.items
        if isinstance(i, Ribs) and i.tabs is not None
    })  # fmt: skip
    if len(tabs) > 1 and tabs[-1] - tabs[0] > 1e-12:
        boards = ", ".join(f"{z * 1e3:g}" for z in tabs)
        raise ValueError(f"The ribs' tabs (`mfg.JigTabs`) stand on different boards, at {boards} mm: give them one.")
    if datum_z is None:
        if not tabs:
            raise ValueError("Give the board's height, `datum_z`: the wing's structure has no tabs (`mfg.JigTabs`).")
        return tabs[0]
    if tabs and abs(float(datum_z) - tabs[0]) > 1e-12:
        raise ValueError(
            f"The board, `datum_z` = {float(datum_z) * 1e3:g} mm, is not that of the ribs' tabs (`mfg.JigTabs`), "
            f"{tabs[0] * 1e3:g} mm: give the same board, or leave out `datum_z`."
        )
    return float(datum_z)


def _pocket(plate: _Plate, feet, datum_z: float, height: float):
    """The outline (shapely, in the board's (x, y)) of a tab where it passes through the rail: the hull of where its side
    edges (up from its `feet`, on both faces of the rib) cross the rail's bottom (the board) and top faces, and of the
    feet of a face that stands above the board (a leaning rib's upper face), which lie between."""
    import shapely

    from aerosandbox.manufacturing.wing_structure import _vertical_extent

    o, a = plate.origin, plate.axes
    points = []
    for u, bottom in feet:
        extent = _vertical_extent(plate.body, u)  # The rib's lower edge, where the tab's side meets it
        top = bottom if extent is None else extent[0]
        for face in (-0.5, 0.5):
            base = o + u * a[:, 0] + face * plate.thickness * a[:, 1]
            for z in (datum_z, datum_z + height):
                v = max((z - base[2]) / a[2, 2], bottom)  # Its foot, where this face's edge stands above the board
                if v > top + 1e-12:
                    where = f"A rib's tab at {plate.origin.round(4).tolist()}"
                    if extent is None:
                        raise ValueError(
                            f"{where} has a side where the rib has ended, such as in the gap of a control surface: move the "
                            "tab, by `x_over_c` of `mfg.JigTabs`."
                        )
                    raise ValueError(f"{where} is shorter than the rail is high ({height * 1e3:g} mm): give a lower `datum_z`.")
                points.append((base + v * a[:, 2])[:2])
    return shapely.convex_hull(shapely.MultiPoint(points))


##### Incidence gauges


def _gauge(wing, structure, rails, f, k, datum_z, thickness, stock, tolerance_deg, outboard=False) -> IncidenceGauge:
    import shapely

    origin, axes, lower = _section(wing, f)
    normal = axes[:, 1]
    side = -1.0 if f < 0.5 and not outboard else 1.0
    name = f"incidence gauge {k + 1}"
    # Against the ribs that stand at the station, whatever their plane, and clear of any other
    spans = [(*_across(p, origin, side * normal), p) for p in structure.plates]
    near = [p for low, high, p in spans if low <= 1e-9 and high >= -1e-9]
    face = max([0.0, *[high for low, high, p in spans if p in near]])
    while True:
        hit = [high for low, high, _ in spans if low < face + thickness - 1e-12 and high > face + 1e-12]
        if not hit:
            break
        face = max(hit)
    origin = origin + side * (face + thickness / 2) * normal  # Parallel to the section: its (u, v) are the section's
    datum = _datum_line(origin, axes, datum_z, thickness, name)

    # Its top edge: below the wing's lower surface, and below the rib's lower edge where a rib stands parallel
    surface = shapely.Polygon([*lower, (lower[-1, 0], -_BIG), (lower[0, 0], -_BIG)])
    rings = [  # The rib's outline in the gauge's (u, v)
        (((p.origin + ring[:, :1] * p.axes[:, 0] + ring[:, 1:] * p.axes[:, 2]) - origin) @ axes)[:, [0, 2]]
        for p in near
        if abs(p.axes[:, 1] @ normal) > onp.cos(_PARALLEL)
        for ring in _rings(p.body)
    ]
    reads = "rib" if rings else "surface"
    u0, u1 = float(lower[0, 0]), float(lower[-1, 0])
    if rings:
        u0, u1 = min(float(onp.min(r[:, 0])) for r in rings), max(float(onp.max(r[:, 0])) for r in rings)
    # Above the lowest edge: the region above each edge; and where no piece of the rib is (between a rib's nose and tail,
    # at a shear web), the region above the wing's lower surface
    above = [
        shapely.Polygon([p, q, (q[0], _BIG), (p[0], _BIG)])
        for uv in rings
        for p, q in zip(uv, onp.roll(uv, -1, axis=0))
        if p[0] != q[0]
    ]
    if rings:
        pieces_along = shapely.union_all([shapely.box(r[:, 0].min(), -_BIG, r[:, 0].max(), _BIG) for r in rings])
        over_surface = shapely.make_valid(shapely.Polygon([*lower, (lower[-1, 0], _BIG), (lower[0, 0], _BIG)]))
        above.append(over_surface.difference(pieces_along))
    body = shapely.Polygon([(u0, datum(u0)), (u1, datum(u1)), (u1, _BIG), (u0, _BIG)])
    # Below the rib's lowest edge, where it reads a rib (inside the wing's surface); else below the surface
    body = body.difference(shapely.union_all(above)) if above else body.intersection(surface)
    body = _clear_of(body, structure.obstacles(f), rails, origin, axes, datum_z)
    pieces = [p for p in getattr(body, "geoms", [body]) if p.geom_type == "Polygon" and p.area > 0]
    if not pieces or any(v <= datum(u) for u, v in lower):
        raise ValueError(_too_high(name, f))
    body = max(pieces, key=lambda p: p.area)
    holes = [onp.asarray(r.coords)[:-1] for r in body.interiors]
    length = float(body.bounds[2] - body.bounds[0])
    return IncidenceGauge(
        name=name,
        span_fraction=f,
        reads=reads,
        angle_deg=float(onp.degrees(onp.arctan2(-axes[2, 0], axes[2, 2]))) + 0.0,  # Not -0.0
        length=length,
        tolerance_deg=float(tolerance_deg),
        edge_tolerance=float(length * onp.tan(onp.radians(tolerance_deg))),
        volume=_plate(name, "incidence_gauge", onp.asarray(body.exterior.coords)[:-1], origin, axes, stock, holes),
    )


def _clear_of(body, obstacles: list, rails: list, origin, axes, datum_z: float):
    """A plate's outline (shapely, in its plane's (u, v)) notched `_RELIEF` clear of the obstacles and the rails."""
    import shapely

    keep_clear = [g for g in [*obstacles, *[_rail_section(r, origin, axes, datum_z) for r in rails]] if g is not None]
    if not keep_clear:
        return body
    return body.difference(shapely.union_all(keep_clear).buffer(_RELIEF, join_style="mitre"))


def _rail_section(rail, origin, axes, datum_z: float):
    """A rail's section by a gauge's mid-plane, in its (u, v): between where the plane's lines at the rail's bottom and
    top faces cross the rail's outline."""
    import shapely

    outline = shapely.Polygon(rail.shape.outline)
    corners = []
    for z in (datum_z, datum_z + rail.shape.thickness):
        # The line of the plane at height z: v(u), as points of the board
        u = onp.array([-1.0, 1.0])
        v = (z - origin[2] - axes[2, 0] * u) / axes[2, 2]
        xyz = origin + u[:, None] * axes[:, 0] + v[:, None] * axes[:, 2]
        cut = outline.intersection(shapely.LineString(xyz[:, :2]))
        for x, y in shapely.get_coordinates(cut):
            s = (onp.array([x, y]) - xyz[0, :2]) @ (xyz[1, :2] - xyz[0, :2]) / onp.sum((xyz[1, :2] - xyz[0, :2]) ** 2)
            uu = u[0] + s * (u[1] - u[0])
            corners.append((uu, (z - origin[2] - axes[2, 0] * uu) / axes[2, 2]))
    return shapely.convex_hull(shapely.MultiPoint(corners)) if len(corners) >= 3 else None
