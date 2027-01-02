"""
A review of a finished design, as a critical colleague would give it (`asb.review()`): what is worth a look, the same
numbers by other analyses at the same lift, its modes, and its sizes at its own scale, in each of its states of flight and
loading. It is a dictionary of its results, in SI units and the shapes of the batch of states, which prints as text, at
most 45 lines.

It gives facts with amounts and points at what is worth a look; it never says that a design is wrong. Warnings for what
is surely wrong (an airfoil whose sides cross) are the analyses' own (`np._dispatch.check_at_solution()`).
"""

from __future__ import annotations

import copy
import functools
import inspect
import threading
import time
import warnings
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox._findings import Finding, _ReviewCheck
from aerosandbox._report import _Report
from aerosandbox.common import _made_about_reference

# Imported by `aerosandbox` before this module anyway: the defaults cost no import
from aerosandbox.aerodynamics.aero_3D.aero_buildup import AeroBuildup
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import _necks
from aerosandbox.aerodynamics.aero_3D.lifting_line import LiftingLine
from aerosandbox.aerodynamics.aero_3D.vortex_lattice_method import VortexLatticeMethod
from aerosandbox.geometry.airfoil.kulfan_airfoil import _kulfan_shape, _thickness_of_values

if TYPE_CHECKING:
    from aerosandbox.geometry.airplane import Airplane
    from aerosandbox.performance import OperatingPoint
    from aerosandbox.weights.mass_properties import MassProperties

# What is surely wrong, or makes the numbers doubtful, comes first, the shape before what follows from it; the rest by
# its amount relative to the part's own size
_FIRST: tuple[_ReviewCheck, ...] = ("sides cross", "almost no chord", "chord beyond the span", "references", "unstable",
                                    "needs more throw than it has", "analyses disagree", "outside the skin")  # fmt: skip
_LINES = 45  # At most, printed

# A change smaller than this part of a wing's largest chord is too small to show in its table (four digits), so it is
# not a finding either: an optimizer holds an inequality to its feasibility tolerance, not exactly.
_RESOLUTION = 1e-3
# The analyses of the second opinion are compared at the same lift: to half the last digit of the CL that the table shows
_CL_TOLERANCE = 0.5e-3
_CM_DIGIT = 0.5e-4  # Half the last digit of the Cm that the table shows: a smaller Cm is trimmed as far as it shows
# The static margin over +-2 degrees of angle of attack is shown beside the local one where the two decide differently
# (`_decide_differently()`): where they differ by more than the least margin that the guides and examples hold, or by
# more than a point of c_ref and fall on different sides of 0 or of that margin
_ALPHA_STEP_DEG = 2.0
_LEAST_MARGIN = 0.05
_MARGINS_ALIKE = 0.01  # Margins as near as this decide alike, whatever sides they fall on: 5.0% and 5.0%
_SECANT = "static margin over ±2°"  # Its row of the table

# The nose radius of the NACA 4-digit airfoils, r / c = 1.1019 (t / c) ** 2 (Abbott and von Doenhoff, "Theory of Wing
# Sections", 1959, eq. 6.3), and the depth of a side's waves (`_deepest_wave()`), over the airfoils of AeroSandbox's
# database (mostly UIUC's), each by its coordinates and its Kulfan fit (measured 2027-01-01): a section is worth a look
# where it is beyond all but a thousandth of them, as the sharpest two of 2,174 are. A rank among real airfoils, not a
# chosen limit.
_DATABASE = "2,174"
_NACA_NOSE = 1.1019
_SHARP = 0.176  # Of NACA's nose radius for the same thickness: the 0.1% quantile
_WAVE = {"upper": 0.0023, "lower": 0.0064}  # Amplitude over the chord, of each side: the 0.1% quantiles
_RARE = "all but 0.1%"

# What the reader misses where a part of the review fails
_MEANING = {
    "Worth a look": "nothing of the geometry is checked",
    "Sizes": "the sizes of the sections are not shown",
    "Second opinion": "its lift, drag and stability are not shown",
    "Modes": "its modes are not shown",
    "Throw": "how far its control surfaces can still move is not shown",
}
_OP_INPUTS = ("velocity", "alpha_deg", "beta_deg", "p", "q", "r")  # Of `OperatingPoint`, and its atmosphere's altitude
_MASS_INPUTS = ("mass", "x_cg", "y_cg", "z_cg", "Ixx", "Iyy", "Izz", "Ixy", "Iyz", "Ixz")


@dataclass
class _Printed:
    """One section of the printout: a title, its lines of text, and its findings; `failed` where its part failed."""

    title: str
    lines: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    failed: bool = False


class DesignReview(_Report):
    """
    What `asb.review()` returns: a dictionary of its results (its keys: see `asb.review()`), which prints as the review,
    at most 45 lines; `review["text"]` is all of it.

    Experimental: its names, arguments and results may change in any 5.x release.
    """


def _ranked(found: list[Finding]) -> list[Finding]:
    """The findings, the surely wrong first, then by their size relative to the part's own; "unstable" in pitch, yaw,
    then roll, whose coefficients are not of one scale."""
    return sorted(found, key=lambda f: (f.check not in _FIRST, _FIRST.index(f.check) if f.check in _FIRST else 0,
                                        0.0 if f.check == "unstable" else -f.size))  # fmt: skip


def _text(head: str, sections: list[_Printed], findings: list[Finding], max_findings: int | None) -> str:
    """
    The review as text: with `max_findings`, at most 45 lines, the sizes, last, cut short where they don't fit; with
    None, all findings and all sizes.
    """
    lines = [head]
    sizes_from = None  # The line where the sizes begin
    for section in sections:
        if section.title.startswith("Sizes"):
            sizes_from = len(lines)
        if section.failed:
            lines += section.lines
        elif section.title == "Worth a look":
            shown = findings if max_findings is None else findings[:max_findings]
            title = "Worth a look" + (f" ({len(shown)} of {len(findings)}; all in review[\"findings\"])" if len(shown) < len(findings) else "")
            lines += [title, *(f"  {f.part}: {f.what}" for f in shown)] if findings else ["Worth a look: nothing found"]
        elif section.lines:
            lines += [section.title, *section.lines]
    if max_findings is not None and len(lines) > _LINES:
        rest = len(lines) - _LINES + 1
        of = " of sizes" if sizes_from is not None and sizes_from < _LINES - 1 else ""
        lines = lines[: _LINES - 1] + [f"  ... {rest} more lines{of}: print(review[\"text\"])"]
    return "\n".join(lines)



def review(
    airplane: "Airplane",
    op_point: "OperatingPoint | None" = None,
    mass_props: "MassProperties | None" = None,
    *,
    analyses: Sequence[Callable[..., Any]] = (
        AeroBuildup, functools.partial(VortexLatticeMethod, spanwise_resolution=4), LiftingLine
    ),
) -> DesignReview:
    """
    Review a design, as a critical colleague would: what is worth a look, the same numbers by independent analyses at the
    same lift, its modes, and its sizes at its own scale. `print()` the review: at most 45 lines. It is a dictionary of
    the same as data (see Returns), such as `review["findings"]`, the surely wrong first, then by their size relative
    to the part's own.

    Experimental: its names, arguments and results may change in any 5.x release.

    It needs only an airplane. With `op_point`, it adds a second opinion: the first analysis at the operating point as
    given, and each other one at the angle of attack that gives the same lift, with the lift, drag, pitching moment,
    neutral point, Cn_beta and Cl_beta of each, about `airplane.xyz_ref`. With `mass_props` too, these are about the
    center of gravity, with the static margin in place of the neutral point, and the modes follow. The static margin is
    the local one, from the derivatives, as the modes see it. Where the one over +-2 degrees of angle of attack (as
    `trim.get_static_margin(alpha_step_deg=2)` takes it, the one to hold in an optimization) differs from it by more
    than 5 points of c_ref, or by more than 1 and they fall on different sides of 0 or of 0.05 (the least margin that
    the guides hold), so that they decide differently, a second row shows it, with a line on where and what to do
    (margins of 5.0% and 5.0% decide alike). `op_point` and `mass_props` may be batches, which broadcast together as
    in `asb.Trim`: (3,) speeds and (2, 1) masses are six states. Then the review shows each quantity's worst state,
    named by its numbers, and its range over the states. Tensors of PyTorch and arrays of JAX are read as their numbers.

    The modes are those of `trim.linearize().modes()`, by the same equations, of each state as given: with the added
    mass of the air, the forces by the first analysis as they change with the speed, the angles and the rates, the
    flight path angle of the `Trim` whose `op_point` it is (else level flight), and the bank of a steady turn at the
    op_point's rates. So for a trimmed state, `asb.review(trim.airplane, trim.op_point, mass_props)` gives the modes
    of `trim.linearize()`. Where the forces don't balance ("Not trimmed"), what is missing is held fixed in body axes,
    as the thrust is there. The thrust, along the flight path, stays the same when the speed changes: where the
    phugoid grows so, but dies out at constant power (a propeller's thrust falls as the speed grows), the line says
    both. An analysis without exact derivatives (`asb.AVL`) gives the modes of `get_modes()` instead, of level flight.

    What it finds (`Finding.check`), each without a chosen threshold but the factor of 2 of "references": an event of
    sign, one of the design's numbers against another, or a rank among the 2,174 airfoils of the database:

    - "sides cross": an airfoil's lower side above its upper one, by the rule of the analyses' warning.
    - "almost no chord": where the wing narrows, with wing on both sides, to a chord smaller than the thickness beside
      it, by the rule of the analyses' warning.
    - "chord beyond the span": a chord that grows outboard to more than the wing's span, as a length in the wrong unit;
      else "chord grows outboard".
    - "hinge bends": a control surface's hinge line that bends in the plane of the wing.
    - "sharp nose", "wavy side": a nose radius, relative to a NACA airfoil's of the same thickness, or a wave of a side,
      beyond all but 0.1% of the airfoils of the database.
    - "outside the skin": an `asb.Volume` (a space inside the airplane) that sticks out into the air. The parts of a
      wing's structure (a `mfg.WingStructure`'s, and those of its kinds hung in a wing's `parts`) are left to
      `aerosandbox.manufacturing.check()`, which judges each by its kind, such as a rib's jig tabs.
    - "needs more throw than it has": a control surface deflected beyond its `deflection_limits_deg`, on either side,
      with the others on its hinge added (see `ControlSurface`), as in a trimmed airplane (`trim.airplane`, whose
      deflections are those of the trim, in each state), by more than the text shows (0.05 deg), by the rule of
      `asb.Trim`'s warning, once for each hinge of a wing, of the surface on it nearest a limit. The review shows how far
      each surface with limits can still move, in the state where it can least.
    - "references": the coefficients refer by default to the first wing (no `main_wing`, and not all of `s_ref`,
      `c_ref` and `b_ref` given), and another wing is more than twice as large, as a canard. The tail volumes are then
      left out.
    - With `mass_props` only, where the moments are about the center of gravity: "unstable", in pitch (static margin),
      yaw (Cn_beta) or roll by sideslip (Cl_beta), by all analyses; and "analyses disagree" on its sign: on the static
      margin's always, and on Cn_beta's where one part of the airplane adds more to it than the whole is by any analysis
      (else they differ in a small number, and only the table says so, as it does for Cl_beta, which an aerobatic
      airplane wants near zero).

    The table of sizes marks a pinched chord: where the chord along the span falls ever faster and then slower again (an
    S), so that it lies below the straight line over it. It is no finding, since sound wings have it too: a blended wing
    body, or a strake beside a section inside the fuselage. A chord that falls fast and then slower all along, as a
    straight inboard trailing edge makes it, lies below that line by design, and is not marked.

    The sizes of an airfoil of coordinates are of its coordinates; its nose radius is of its Kulfan fit ("-" where it is
    more than half the thickness, where it means nothing), and its waves those that both have. For a design of an
    optimization, give its numbers: `asb.review(sol(airplane), sol(op_point), sol(mass_props))`; what holds the optimum
    is in `sol.requirements()`, `sol.sensitivity_report()` and `sol.validity_report()`. What a process can make is
    checked by `aerosandbox.manufacturing.check()`.

    A part of the review that fails says what the reader misses, keeps the error as text (such as "ValueError: ...") in
    `review["errors"]`, and warns (a `RuntimeWarning`), so that `warnings.simplefilter("error")` raises it.

    What it costs (`review["seconds"]`; measured on a wing, tail and fin of 3, 3 and 2 cross-sections, and on a glider
    of 15): the geometry alone, without `op_point`, about 5 ms, or up to 13 ms where an airfoil is new (each is measured
    once for the same numbers), so a loop of 1000 reviews takes about 5 s. With `op_point`, the second opinion takes
    0.2 s and 0.7 s there, most of it the lattice (2.7 s a state on a glider of 15 cross-sections and Kulfan airfoils of
    its own). Ask for less with `analyses=(asb.AeroBuildup,)`: no second opinion, about 0.04 s on top of the geometry.
    With `mass_props`, the modes add about one more run of the first analysis: 0.07 s for four speeds of a glider of 2
    cross-sections a wing, 0.3 s for one state of the glider of 15 (9% and 13% of the review with its second opinion).
    With the lattice as the first analysis, they take about 11 of its runs, since its geometry scales with the Mach
    number, which the speed changes: 4.7 s for one state of that glider.
    With `mass_props`, the static margin over +-2 degrees adds one run of each analysis without derivatives, at both
    angles of all states: 0.35 to 0.47 s for three states of a glider of 3 cross-sections a wing (with the modes).

    Parameters
    ----------
    airplane : Airplane
        The design, with numbers.
    op_point : OperatingPoint | None
        The flight conditions to analyze it at, such as the design point, or a batch of them.
    mass_props : MassProperties | None
        Its mass properties, or a batch of them: moments about each center of gravity, and the modes.
    analyses : Sequence[Callable[..., Any]]
        The analyses of the second opinion, the first as the reference: classes such as `asb.AeroBuildup`, or
        `functools.partial(asb.AeroBuildup, model_size="medium")` to set their options, as `asb.Trim` takes them. Each
        is called as `analysis(airplane=..., op_point=...)`, with `airplane.xyz_ref` at the centers of gravity (one with an
        `xyz_ref` of its own, as from a `functools.partial`, is made again with `xyz_ref=` these), and its
        `run_with_stability_derivatives()` gives "CL", "CLa", "x_np", "Cnb", "Clb" and others. The modes come from the
        first, whose `run()` they differentiate. Names are shown from the class; two of one class with the
        options in which they differ. The lattice has the lifting line's strips: 4 per section, 10 chordwise.

    Returns
    -------
    DesignReview
        A dictionary that prints as the review, in SI units (and degrees where the key ends in "_deg"); values of the
        states are arrays in the shape of their batch, broadcast, and numbers where there is no batch. What was not
        computed is {} where it is a dictionary, and None where it is an array or a number:

        * "findings": a list of `Finding`s, the worst first; empty where nothing is found. Their `amount` is in their
          `unit` (mm, mm^2, deg), as printed; each `Finding.data` says where, by index, and gives the numbers it
          compares in SI units. Where: "wing" in `airplane.wings` (read-only copies), and "path" of the part as given,
          which a program can change: (2,) is `airplane.parts[2]`, (2, 0) is `airplane.parts[2].parts[0]` (None for a
          volume that a structure builds); "xsecs", a list of the indices of its cross-sections in `wing.xsecs`, and
          "places", a list of those of each place of its kind; "states", a list of the indices of states in their
          batch, as tuples (() where there is no batch), the worst first. The numbers: such as "chords", "span",
          "depth", "chord" and "thickness_beside" [m]; "values" of each analysis, of the quantity "key", in the first
          of "states".
        * "references": "s_ref" [m^2], "c_ref" and "b_ref" [m] of the coefficients.
        * "states": "shape" of their batch, and "names" of each, such as "14 m/s, 0.8 kg", an array of strings in that
          shape (a string where there is no batch); {} without `op_point` and `mass_props`.
        * "analyses": by the name of each analysis, its "alpha_deg" (at the same lift as the first's), "CL", "CD"
          (None for the lattice, whose drag is induced only), "Cm", "x_np", "static_margin" (local, of "c_ref"; None
          without `mass_props`), "static_margin_secant" (over +-2 degrees of angle of attack, always computed; None
          without `mass_props`), "static_margin_secant_past_stall" (where its upper end lifts less than the state: past
          the maximum lift, so the range includes the stall, as `Trim.get_static_margin()` warns; the table leaves those
          out; None without `mass_props`), "Cnb", "Clb", and "analysis_confidence" (None where the analysis doesn't
          give it); {} without `op_point`.
        * "spread": the same keys, the largest value less the smallest of the analyses that give it.
        * "not_trimmed": where a moment of the first analysis about the CG (Cl, Cm or Cn, with that of the thrust of the
          `propulsors` of the `Trim` whose `op_point` it is, less what the steady rotation of a turn needs) is more than
          the analyses differ; None without `mass_props`.
        * "least_confidence": NeuralFoil's least "value", and where: "wing", "path", "xsecs" and "states" as in
          `Finding.data`; {} where no analysis gives it.
        * "modes": as `trim.linearize().modes()` gives them (the names and keys of `get_modes()`), by the first
          analysis; {} without `mass_props`.
        * "throw": by the name of each control surface with `deflection_limits_deg`, its "deflection_deg" in each state,
          its "deflection_limits_deg" (least, greatest), and "left_deg", how far its hinge can still move to the nearer
          one, the least of its sides (the mirrored side of one that is not symmetric deflects the other way), negative
          beyond it; {} where no surface has limits. Of a name on several wings, the deflection and the limits are
          those of the side with the least throw left.
        * "sizes": by the name of each wing, of each cross-section: "from_root" along the span, "chord", "twist_deg",
          "thickest" and its "thickest_x_over_c", "thinnest" (between 5% and 95% of the chord) and its
          "thinnest_x_over_c", "nose_radius", "trailing_edge_thickness", "pinched" (how much narrower than a straight
          line; NaN where not pinched), "shown" (in the printed table); and of the wing, "span", "area",
          "aspect_ratio", "taper_ratio", "mean_dihedral_angle_deg", "mean_aerodynamic_chord", "tail_volume_horizontal"
          and "tail_volume_vertical" (None where not given); so `pandas.DataFrame(review["sizes"]["Wing"])` is a table of
          the cross-sections. By the name of each fuselage, its "length" and "widest".
        * "seconds": what each part took: "geometry", "findings", "sizes", "second_opinion" (with each analysis's, by
          its name), "throw" and "modes".
        * "errors": of what failed, such as "ValueError: ...", by the names of the parts of "seconds" and of the
          analyses.
        * "text": the whole review, all findings and all sizes, where the printout cuts them short.

    Examples
    --------
    >>> print(asb.review(airplane, asb.OperatingPoint(velocity=10, alpha_deg=3), mass_props))
    >>> assert not asb.review(airplane)["findings"]
    """
    return _Reviewer(airplane, op_point, mass_props, analyses).review


def _f(x) -> float:
    """A number, from a number or an array of one."""
    return float(onp.ravel(onp.asarray(x, dtype=float))[0])


def _mm(x) -> str:
    """A length [m] in mm, to a tenth of a mm below a meter, then to a mm."""
    x = 1e3 * _f(x)
    return f"{x:.1f}" if abs(x) < 1e3 else f"{x:.0f}"


def _digits(x: float, n: int) -> str:
    """A number to n significant digits, without an exponent below a million, such as 60000 for 6e4."""
    return f"{float(f'{x:.{n}g}'):g}"


def _y(x) -> str:
    """A place along the span [m], in whole mm."""
    return f"{1e3 * _f(x):.0f}"


def _upper_hull(x: onp.ndarray, y: onp.ndarray) -> list[int]:
    """The indices of the upper convex hull of points sorted by x, by Andrew's monotone chain."""
    hull: list[int] = []
    for k in range(len(x)):
        while len(hull) >= 2 and (x[hull[-1]] - x[hull[-2]]) * (y[k] - y[hull[-2]]) - (y[hull[-1]] - y[hull[-2]]) * (
            x[k] - x[hull[-2]]
        ) >= 0:
            hull.pop()
        hull.append(k)
    return hull


def _off_line(s: onp.ndarray, points: onp.ndarray, j: int) -> float:
    """How far point j lies from the straight line between its neighbors, at its place `s` along them."""
    f = (s[j] - s[j - 1]) / (s[j + 1] - s[j - 1]) if s[j + 1] != s[j - 1] else 0.5
    return float(onp.linalg.norm(points[j] - points[j - 1] - f * (points[j + 1] - points[j - 1])))


_X_ALL = onp.linspace(0.0025, 0.9975, 400)
_X_INNER = onp.linspace(0.05, 0.95, 181)  # "Thinnest" is between 5% and 95% of the chord: the edges are thin by design
_X_SIDE = (1 - onp.cos(onp.linspace(0, onp.pi, 301))) / 2
# The shapes of the last airfoils reviewed, by their numbers (`wing._airfoil_key()`): a wing repeats its airfoils, and a
# loop of reviews its designs' airfoils. Most of the cost of a review of the geometry is in measuring them.
_SHAPES: dict[tuple, dict[str, Any]] = {}
_SHAPES_SIZE = 256
_SHAPES_LOCK = threading.Lock()  # Threads may review at once: their evictions go under it


def _airfoil_shape(airfoil) -> dict[str, Any]:
    """
    An airfoil's shape numbers, as parts of its chord: those of an airfoil of coordinates are of its coordinates; its
    nose radius is of its Kulfan fit (three points of coordinates don't give a curvature), and its waves are those that
    both have. Whether its sides cross is the analyses' rule (`kulfan_airfoil._sides_cross()`), and "largest" the
    largest thickness of the Kulfan shape that the analyses give NeuralFoil (for their rule of necks). Measured once
    for the same numbers.
    """
    from aerosandbox.geometry.airfoil.kulfan_airfoil import KulfanAirfoil, _sides_cross
    from aerosandbox.geometry.wing import _airfoil_key

    key = _airfoil_key(airfoil)
    known = _SHAPES.get(key) if key is not None else None  # One lookup: another thread may evict it meanwhile
    if known is not None:
        return known
    out: dict[str, Any] = {
        "thickest": onp.nan, "thickest_x": onp.nan, "thinnest": onp.nan, "thinnest_x": onp.nan, "crossing": None,
        "nose": onp.nan, "nose_ratio": onp.nan, "TE": onp.nan, "waves": {}, "largest": onp.nan,
    }  # fmt: skip
    kulfan = airfoil if isinstance(airfoil, KulfanAirfoil) else None
    if kulfan is None and airfoil is not None and airfoil.coordinates is not None:
        kulfan = airfoil.to_kulfan_airfoil()
    if kulfan is not None:  # Else an airfoil of a name without coordinates: no shape to measure
        own = None if isinstance(airfoil, KulfanAirfoil) else airfoil
        shape = kulfan if own is None else own
        t_all = onp.asarray(shape.local_thickness(_X_ALL), dtype=float)
        t_inner = onp.asarray(shape.local_thickness(_X_INNER), dtype=float)
        i, j = int(onp.argmax(t_all)), int(onp.argmin(t_inner))
        out.update({
            "thickest": t_all[i], "thickest_x": _X_ALL[i], "thinnest": t_inner[j], "thinnest_x": _X_INNER[j],
            "crossing": _sides_cross(airfoil), "TE": _f(shape.TE_thickness),
        })  # fmt: skip
        r = _f(kulfan.LE_radius())
        if r <= t_all[i] / 2:  # A larger one means nothing: a fit of a plate with square edges, say
            out["nose"] = r
            out["nose_ratio"] = r / (_NACA_NOSE * t_all[i] ** 2) if t_all[i] > 0 else onp.nan
        out["waves"] = {side: _deepest_wave(kulfan, own, side) for side in ("upper", "lower")}
    neck_shape = _kulfan_shape(airfoil)
    if neck_shape is not None:
        out["largest"] = float(onp.max(_thickness_of_values(*[np.get_value(x) for x in neck_shape._shape_arrays()],
                                                            neck_shape.N1, neck_shape.N2)[1]))  # fmt: skip
    if key is not None:
        with _SHAPES_LOCK:
            _SHAPES[key] = out
            if len(_SHAPES) > _SHAPES_SIZE:
                _SHAPES.pop(next(iter(_SHAPES)), None)
    return out


def _section_sizes(airfoil, chord: float) -> dict[str, Any]:
    """A section's sizes [m], from its airfoil's shape (`_airfoil_shape()`), with "t_over_c" and its shape numbers."""
    shape = _airfoil_shape(airfoil)
    return {**shape, "t_over_c": shape["thickest"], **{k: chord * shape[k] for k in ("thickest", "thinnest", "nose", "TE")}}


def _waves(x: onp.ndarray, y: onp.ndarray) -> list[tuple[float, float, float]]:
    """
    The waves of a side given by points along it, x rising and y outward: (amplitude, start, end), as fractions of the
    chord.

    A wave is a hollow (which a film stretched over the side would bridge) with a crest behind it: the side bulges out
    again before the trailing edge. Its amplitude is the smaller of the two: the hollow's depth under the film, and the
    crest's height over the straight line from the hollow's end to the trailing edge. So a hollow that runs out at the
    trailing edge, the side's own kind (the reflex of an upper side, the aft camber of a lower one), has none.
    """
    hull = _upper_hull(x, y)  # The film's points of contact
    found = []
    for a, b in zip(hull[:-1], hull[1:]):
        if b - a < 2 or x[b] <= x[a] or x[-1] <= x[b]:
            continue
        film = y[a] + (y[b] - y[a]) * (x[a + 1 : b] - x[a]) / (x[b] - x[a])
        depth = float(onp.max(film - y[a + 1 : b]))
        chord_behind = y[b] + (y[-1] - y[b]) * (x[b:] - x[b]) / (x[-1] - x[b])
        crest = float(onp.max(y[b:] - chord_behind))
        found.append((min(depth, crest), float(x[a]), float(x[b])))
    return found


def _deepest_wave(kulfan, own, side: str) -> tuple[float, float, float]:
    """
    The largest wave of a side of an airfoil (see `_waves()`), zeros if there is none. Of an airfoil of coordinates
    (`own`), a wave of its fit counts only as deep as the coordinates have one at the same place: a fit of few points can
    wave where they are straight.
    """
    sign = 1.0 if side == "upper" else -1.0
    xy = onp.asarray(kulfan.upper_coordinates(_X_SIDE) if side == "upper" else kulfan.lower_coordinates(_X_SIDE), dtype=float)
    fitted = _waves(xy[:, 0], sign * xy[:, 1])
    if own is not None:
        xy = onp.asarray(own.upper_coordinates()[::-1] if side == "upper" else own.lower_coordinates(), dtype=float)
        xy = xy[onp.argsort(xy[:, 0], kind="stable")]
        measured = _waves(xy[:, 0], sign * xy[:, 1])
        fitted = [(min(a, max((m for m, s, e in measured if s < end and start < e), default=0.0)), start, end)
                  for a, start, end in fitted]  # fmt: skip
    return max(fitted, default=(0.0, 0.0, 0.0))


def _analysis_names(analyses: Sequence[Callable[..., Any]]) -> list[str]:
    """
    The name of each analysis, from its class, such as "AeroBuildup"; where two are of one class (`functools.partial`s
    of it), with the options in which they differ, such as "AeroBuildup(model_size='medium')".
    """

    def split(analysis) -> tuple[Any, dict[str, Any]]:
        if isinstance(analysis, functools.partial):
            return analysis.func, dict(analysis.keywords)
        return analysis, {}

    def show(value) -> str:
        text = f"{value:g}" if isinstance(value, float) else repr(value)
        return text if len(text) <= 24 else text[:21] + "..."

    parts = [split(a) for a in analyses]
    names = []
    for func, keywords in parts:
        name = getattr(func, "__name__", type(func).__name__)
        kin = [k for f, k in parts if f is func]
        if len(kin) > 1:
            try:
                defaults = {k: p.default for k, p in inspect.signature(func).parameters.items() if p.default is not p.empty}
            except (TypeError, ValueError):  # A callable without a signature
                defaults = {}
            full = [{**defaults, **k} for k in kin]
            keys = dict.fromkeys(key for f in full for key in f)
            differ = [key for key in keys if len({show(f.get(key)) for f in full}) > 1]
            mine = {**defaults, **keywords}
            name += f"({', '.join(f'{key}={show(mine.get(key))}' for key in differ)})" if differ else ""
        names.append(name)
    for name in set(names):  # Still the same: by their place
        if names.count(name) > 1:
            for k, i in enumerate(i for i, n in enumerate(names) if n == name):
                names[i] = f"{name} #{k + 1}"
    return names


def _is_of(analysis: Callable[..., Any], kind: type) -> bool:
    """Whether an analysis, or a `functools.partial` of one, is of a class."""
    func = analysis.func if isinstance(analysis, functools.partial) else analysis
    return isinstance(func, type) and issubclass(func, kind)


@dataclass
class _States:
    """
    The states of flight and loading: `op_point`, `mass_props` and the airplane's own batch (its deflections, as a
    `Trim` of a batch sets them, and without `mass_props` its `xyz_ref`) broadcast together, and flattened.
    """

    n: int
    shape: tuple[int, ...]  # Of their batch, broadcast; () for one state
    op_point: "OperatingPoint | None"  # Each input a vector of n, the velocity always
    mass_props: "MassProperties | None"
    description: str  # Such as "6 states: 10 to 14 m/s, 0.6 to 0.8 kg, CG at x = 70 mm"
    names: list[str]  # Of each state, by the numbers in which they differ, such as "14 m/s, 0.8 kg"
    short: list[str]  # The same, by only those that the others don't determine, such as "14 m/s" where alpha follows speed
    deflections: dict[int, onp.ndarray]  # Of each control surface of a batch (its place in `_control_surfaces()`): (n,)
    xyz_ref: onp.ndarray | None  # (n, 3): the airplane's, in each state; None with `mass_props`


def _xyz_of(xyz_ref) -> list:
    """The x, y and z of a point, or of a batch of points: (..., 3), or a list of three arrays."""
    return list(xyz_ref) if isinstance(xyz_ref, (list, tuple)) else [onp.asarray(xyz_ref, dtype=float)[..., i] for i in range(3)]


def _get_states(op: "OperatingPoint | None", mass: "MassProperties | None", airplane: "Airplane") -> _States:
    shapes = [op._batch_shape()] if op is not None else []
    if mass is not None:
        shapes += [onp.shape(getattr(mass, k)) for k in _MASS_INPUTS]
    surfaces = airplane._control_surfaces()
    batched = {i: s for i, s in enumerate(surfaces) if onp.ndim(s.deflection_deg) > 0}
    shapes += [onp.shape(s.deflection_deg) for s in batched.values()]
    xyz = _xyz_of(airplane.xyz_ref)
    if mass is None:  # (Else each analysis is about the centers of gravity)
        shapes += [onp.shape(v) for v in xyz]
    shape = onp.broadcast_shapes(*shapes)
    n = int(onp.prod(shape))

    def flat(x) -> onp.ndarray:
        return onp.reshape(onp.broadcast_to(onp.asarray(x, dtype=float), shape), n)

    op_n = mass_n = None
    inputs: list[tuple[str, onp.ndarray]] = []  # (what, its value in each state)
    if op is not None:
        op_n = op._map_inputs(flat)
        op_n.velocity = flat(op.velocity)  # Each analysis gets a vector of states, of one state too
        inputs += [(k, onp.broadcast_to(onp.asarray(getattr(op_n, k), dtype=float), (n,))) for k in _OP_INPUTS]
        inputs.append(("altitude", onp.broadcast_to(onp.asarray(op_n.atmosphere.altitude, dtype=float), (n,))))
    if mass is not None:
        mass_n = copy.copy(mass)
        for k in _MASS_INPUTS:
            setattr(mass_n, k, flat(getattr(mass, k)))
        inputs += [(k, getattr(mass_n, k)) for k in ("mass", "x_cg", "y_cg", "z_cg")]
    deflections = {i: flat(s.deflection_deg) for i, s in batched.items()}
    named: dict[str, onp.ndarray] = {}  # One of each name, as `Trim` sets them
    for i, d in deflections.items():
        named.setdefault(f"{batched[i].name} [deg]", d)
    inputs += list(named.items())

    def show(what: str, values: onp.ndarray) -> str:
        lo, hi = float(onp.min(values)), float(onp.max(values))
        if what.endswith("_cg"):
            return f"CG at {what[0]} = {_mm(lo)} mm" if lo == hi else f"CG at {what[0]} = {_mm(lo)} to {_mm(hi)} mm"
        if what == "mass":
            unit, k = ("kg", 1.0) if hi >= 1 else ("g", 1e3)
            return f"{_digits(k * lo, 4)} {unit}" if lo == hi else f"{_digits(k * lo, 4)} to {_digits(k * hi, 4)} {unit}"
        span = _digits(lo, 3) if lo == hi else f"{_digits(lo, 3)} to {_digits(hi, 3)}"
        if what.endswith(" [deg]"):  # A deflection
            return f"{what[:-6]} {span} deg"
        return {"velocity": f"{span} m/s", "alpha_deg": f"alpha {span} deg", "beta_deg": f"beta {span} deg",
                "p": f"p {span} rad/s", "q": f"q {span} rad/s", "r": f"r {span} rad/s",
                "altitude": f"{span} m altitude"}[what]  # fmt: skip

    varying = [(w, v) for w, v in inputs if onp.ptp(v) > 0]
    # Named by speed, mass and CG where given, and by all that differs between the states
    described = [show(w, v) for w, v in inputs if w in ("velocity", "mass", "x_cg") or onp.ptp(v) > 0]
    description = ", ".join(described) if n == 1 else f"{n} states: {', '.join(described)}"
    names = [", ".join(show(w, v[i : i + 1]) for w, v in varying) or f"state {i}" for i in range(n)]
    kept: list[tuple[str, onp.ndarray]] = []  # Those that the ones before don't determine
    for w, v in varying:
        if kept:
            groups = onp.ravel(onp.unique(onp.stack([k for _, k in kept], axis=1), axis=0, return_inverse=True)[1])
            if all(onp.ptp(v[groups == g]) == 0 for g in onp.unique(groups)):
                continue
        kept.append((w, v))
    short = [", ".join(show(w, v[i : i + 1]) for w, v in kept) or f"state {i}" for i in range(n)]
    xyz_n = None if mass is not None else onp.stack([flat(v) for v in xyz], axis=-1)
    return _States(n, tuple(shape), op_n, mass_n, description, names, short, deflections, xyz_n)


class _Reviewer:
    """What `review()` does, step by step; its result is `self.review`."""

    def __init__(self, airplane, op_point, mass_props, analyses):
        from aerosandbox.common import _find_in, _get_numbers

        if _find_in([airplane, op_point, mass_props], lambda x: x if np.is_symbolic(x) else None) is not None:
            raise TypeError(
                "A design review takes numbers, and these contain variables of an optimization. After the solve, "
                "give `asb.review(sol(airplane), sol(op_point), sol(mass_props))`."
            )
        if len(analyses) == 0:
            raise ValueError("Give at least one analysis, such as `analyses=(asb.AeroBuildup,)`.")
        # Tensors of PyTorch and arrays of JAX as their numbers, once: all that follows reads numbers
        airplane, op_point, mass_props = _get_numbers([airplane, op_point, mass_props])
        self.airplane = airplane
        self.op_point = op_point
        self.mass_props = mass_props
        self.analyses = tuple(analyses)
        self.names = _analysis_names(self.analyses)
        self.states = (_get_states(op_point, mass_props, airplane) if op_point is not None or mass_props is not None
                       else None)  # fmt: skip
        self.seconds: dict[str, float] = {}
        self.errors: dict[str, str] = {}  # Of the parts that failed: "ValueError: ..."
        self.data: dict[str, Any] = {"sizes": {}, "analyses": {}, "spread": {}, "not_trimmed": None,
                                     "least_confidence": {}, "modes": {}, "throw": {}}  # fmt: skip
        self._first: dict[str, onp.ndarray] | None = None  # The first analysis's results, for the modes
        self._first_names: list[str] = []  # The analyses that gave results
        self._components: Any = None  # Its wings' results, where it gives them (`AeroBuildup`)
        # Where the state is not trimmed; of each state, its worst moment ("Cl", "Cm" or "Cn"), the first's value of it less
        # what the rotation needs, and the spread of the analyses
        self._untrimmed: tuple[onp.ndarray, onp.ndarray, onp.ndarray, onp.ndarray] | None = None
        sections: list[_Printed] = []
        start = time.perf_counter()
        try:
            self._measure()
            measured: Exception | None = None
        except Exception as error:  # Said in both sections that need it, and warned of (see `_failed()`)
            measured = error
        self.seconds["geometry"] = time.perf_counter() - start
        # The findings first, whose places the table of sizes shows; it prints last
        for title, key, make in (("Worth a look", "findings", self._geometry_findings), ("Sizes", "sizes", self._sizes),
                                 ("Second opinion", "second_opinion", self._second_opinion),
                                 ("Throw", "throw", self._throw), ("Modes", "modes", self._modes)):  # fmt: skip
            start = time.perf_counter()
            failed = measured if key in ("findings", "sizes") else None
            section: _Printed | None = None
            if failed is None:
                try:
                    section = make()
                except Exception as error:
                    failed = error
            if failed is not None:
                section = _failed(title, failed)
                self.errors[key] = f"{type(failed).__name__}: {failed}"
            self.seconds[key] = time.perf_counter() - start
            if section is not None:
                sections.append(section)
        sections.sort(key=lambda s: s.title.startswith("Sizes"))
        head = f"Design review of {airplane.name}"
        references = self._references if measured is None else {}
        if references:  # The references of all coefficients
            head += (f": b_ref {_mm(references['b_ref'])} mm, s_ref {references['s_ref']:.4g} m^2, "
                     f"c_ref {_mm(references['c_ref'])} mm")  # fmt: skip
        if self.states is not None:
            head += f"; {self.states.description}"
        findings = _ranked([f for s in sections for f in s.findings])
        states = {} if self.states is None else {
            "shape": self.states.shape, "names": self._shaped(onp.array(self.states.names, dtype=object))}  # fmt: skip
        self.review = DesignReview(
            _text(head, sections, findings, max_findings=6), findings=findings, references=references, states=states,
            **self.data, seconds=self.seconds, errors=self.errors, text=_text(head, sections, findings, max_findings=None),
        )  # fmt: skip

    def _index(self, state: int) -> tuple[int, ...]:
        """The index of a state in the batch, from its place among the n: () where there is no batch."""
        assert self.states is not None
        return tuple(int(i) for i in onp.unravel_index(state, self.states.shape))

    def _shaped(self, x: onp.ndarray) -> Any:
        """Values of the states (n,) in the shape of their batch; a number where there is no batch."""
        assert self.states is not None
        x = onp.reshape(x, self.states.shape)
        return x.item() if x.ndim == 0 else x

    ### The geometry
    def _measure(self) -> None:
        """The numbers of each wing's sections, for the sizes and the findings."""
        from aerosandbox.geometry.wing import Wing

        self._wings = list(self.airplane.wings)  # Placed copies: each call of `airplane.wings` makes new ones
        # Where each part is in the tree as given, which a program can change: its path of indices in `parts`; and the
        # parts hung in a wing's `parts`
        self._paths: dict[int, tuple[int, ...]] = {}
        self._in_wings: set[int] = set()

        def walk(parts, at: tuple[int, ...], in_wing: bool) -> None:
            for i, part in enumerate(parts):
                self._paths[id(part)] = (*at, i)
                if in_wing:
                    self._in_wings.add(id(part))
                walk(getattr(part, "parts", ()), (*at, i), in_wing or isinstance(part, Wing))

        walk(self.airplane.parts, (), False)
        self._wing_paths = [self._path(wing) for wing in self._wings]
        self._wing_names = _names(self._wings, "wings")
        self._geometry: list[dict] = []
        for wing, name in zip(self._wings, self._wing_names):
            if len(wing.xsecs) < 2:
                raise ValueError(f"{name} has {'only one cross-section' if wing.xsecs else 'no cross-sections'}, but a wing needs two or more.")
            chords = onp.array([_f(x.chord) for x in wing.xsecs])
            quarter = onp.asarray(wing._compute_points(0.25), dtype=float)  # (n, 3)
            s = onp.concatenate([[0.0], onp.cumsum(onp.linalg.norm(onp.diff(quarter[:, 1:], axis=0), axis=1))])
            # Along the span from the root: for a wing that is not mirrored, such as a fin, the end nearer the
            # airplane's reference point, whichever way its sections run
            ref = onp.array([_f(v) for v in _xyz_of(self.airplane.xyz_ref)])[1:]  # (Of the first state of a batch)
            if not wing.symmetric and onp.linalg.norm(quarter[-1, 1:] - ref) < onp.linalg.norm(quarter[0, 1:] - ref):
                s = s[-1] - s
            sizes = [_section_sizes(x.airfoil, c) for x, c in zip(wing.xsecs, chords)]
            # The wing's own numbers, once, for the sizes and the findings
            numbers = {"span": _f(wing.span()), "area": _f(wing.area()), "aspect_ratio": _f(wing.aspect_ratio()),
                       "taper_ratio": _f(wing.taper_ratio()), "mean_dihedral_angle_deg": _f(wing.mean_dihedral_angle_deg()),
                       "mean_aerodynamic_chord": _f(wing.mean_aerodynamic_chord())}  # fmt: skip
            self._geometry.append({"chords": chords, "s": s, "sizes": sizes, "quarter": quarter, "flagged": set(), "pinched": {},
                                   "pinch_depth": {}, "numbers": numbers})  # fmt: skip
        # The references of all coefficients, once
        self._references = {} if not (self._wings or list(self.airplane.fuselages)) else {
            key: _f(getattr(self.airplane, key)) for key in ("s_ref", "c_ref", "b_ref")}  # fmt: skip
        # References by default of a first wing less than half as large as another: a tail or a canard, whose coefficients
        # are more than twice those of that wing, not a partner of it as in a biplane or a tandem
        small = self.airplane._small_first_wing()
        areas = [g["numbers"]["area"] for g in self._geometry]
        self._small_first = small if small is not None and areas[small[1]] > 2 * areas[0] else None

    def _path(self, placed) -> tuple[int, ...] | None:
        """The path in `airplane.parts` of the part that a placed copy is of; None for one built, as a structure's volume."""
        from aerosandbox.geometry.parts import _source

        return self._paths.get(id(placed), self._paths.get(id(_source(placed))))

    def _of_structure(self, volume) -> bool:
        """Whether a placed volume as given is of a structure's kinds, hung in a wing's `parts`: a part of the wing's
        structure, as `mfg.check()` judges it."""
        from aerosandbox.geometry.parts import _source

        if id(_source(volume)) not in self._in_wings:
            return False
        from aerosandbox.manufacturing.checks import _STRUCTURE

        return volume.group in _STRUCTURE

    def _sizes(self) -> _Printed:
        section = _Printed("Sizes [mm, deg]: from root along the span; thickest, and at x/c; thinnest between 5% and 95% of "
                          "the chord; TE: trailing edge")  # fmt: skip
        airplane = self.airplane
        # The main wing, which gives the references (see `Airplane.main_wing`)
        names = [w.name for w in self._wings]
        main = None if not self._wings else 0 if airplane.main_wing is None else names.index(airplane.main_wing)
        S, c, b = (self._references[key] for key in ("s_ref", "c_ref", "b_ref")) if self._wings else (0.0, 0.0, 0.0)
        main_center = _f(self._wings[main].aerodynamic_center()[0]) if main is not None else 0.0  # For tail volumes
        for k, (wing, g) in enumerate(zip(self._wings, self._geometry)):
            name = self._wing_names[k]
            chords, s, sizes = g["chords"], g["s"], g["sizes"]
            n = len(chords)
            data: dict[str, Any] = {**g["numbers"], "tail_volume_horizontal": None, "tail_volume_vertical": None}
            line = (f"  {name}: span {_mm(data['span'])}, area {data['area']:.4g} m^2, AR {data['aspect_ratio']:.3g}, "
                    f"taper {data['taper_ratio']:.2f}, dihedral {data['mean_dihedral_angle_deg']:.1f}, "
                    f"MAC {_mm(data['mean_aerodynamic_chord'])}")  # fmt: skip
            if main is not None and k != main and data["area"] < S and self._small_first is None:
                # Tail volumes, of wings smaller than s_ref (no function of AeroSandbox gives them): by the x distance
                # of the aerodynamic centers, with the references of the coefficients
                lever = _f(wing.aerodynamic_center()[0]) - main_center
                v_h = _f(wing.area("xy")) * lever / (S * c)
                v_v = _f(wing.area("xz")) * lever / (S * b)
                volumes = [f"{abs(v):.3g} {kind}" for v, kind in ((v_h, "horizontal"), (v_v, "vertical")) if abs(v) >= 0.001]
                ahead = ", ahead of the main wing" if lever < 0 else ""
                line += f"; tail volume {', '.join(volumes)}{ahead}" if volumes else ""
                data.update(tail_volume_horizontal=v_h, tail_volume_vertical=v_v)
            section.lines.append(line)
            rows = [("from root", "chord", "thickest", "at x/c", "thinnest", "nose radius", "TE", "twist")]
            # The sections that are not on straight lines between their neighbors (in place, chord, thickness and
            # twist), and those of its findings; of more than 8, the ends, five between, and those of its findings
            tolerance = _RESOLUTION * max(float(chords.max()), 1e-12)
            twists = onp.array([_f(x.twist_deg) for x in wing.xsecs])
            thickest = onp.array([z["thickest"] for z in sizes])
            show = [0, *g["flagged"], n - 1]
            for i in range(1, n - 1):
                f = (s[i] - s[i - 1]) / (s[i + 1] - s[i - 1]) if s[i + 1] != s[i - 1] else 0.5
                off = [abs(v[i] - v[i - 1] - f * (v[i + 1] - v[i - 1])) for v in (chords, thickest, twists)]
                point = onp.linalg.norm(g["quarter"][i] - g["quarter"][i - 1] - f * (g["quarter"][i + 1] - g["quarter"][i - 1]))
                if not max(off[0], off[1], point) <= tolerance or off[2] > 0.005:  # The twist as the table shows it
                    show.append(i)
            show, between = sorted(set(show)), "; the others on straight lines between"
            if len(show) > 8:
                show, between = sorted({0, n - 1, *onp.linspace(0, n - 1, 7).round().astype(int), *g["flagged"]}), ""

            def mm(x) -> str:
                return "-" if onp.isnan(x) else _mm(x)

            marks = [""]  # After each row: a pinched chord's
            for i in sorted(show, key=lambda i: s[i]):
                z = sizes[i]
                rows.append((_mm(s[i]), _mm(chords[i]), mm(z["thickest"]), "-" if onp.isnan(z["thickest_x"]) else
                             f"{z['thickest_x']:.2f}", mm(z["thinnest"]), mm(z["nose"]), mm(z["TE"]),
                             f"{_f(wing.xsecs[i].twist_deg):.2f}"))  # fmt: skip
                marks.append(f"   <- {g['pinched'][i]}" if i in g["pinched"] else "")
            widths = [max(len(r[k]) for r in rows) for k in range(len(rows[0]))]
            section.lines += ["    " + "  ".join(v.rjust(w) for v, w in zip(r, widths)) + mark for r, mark in zip(rows, marks)]
            # Each cross-section's, in the order of the wing's: whether the table shows it, and how much narrower than a
            # straight line its chord is where it is pinched
            self.data["sizes"][name] = {
                "from_root": s.copy(), "chord": chords.copy(), "twist_deg": twists,
                **{key: onp.array([z[own] for z in sizes]) for key, own in (
                    ("thickest", "thickest"), ("thickest_x_over_c", "thickest_x"), ("thinnest", "thinnest"),
                    ("thinnest_x_over_c", "thinnest_x"), ("nose_radius", "nose"), ("trailing_edge_thickness", "TE"))},
                "pinched": onp.array([g["pinch_depth"].get(i, onp.nan) for i in range(n)]),
                "shown": onp.isin(onp.arange(n), show), **data}  # fmt: skip
            if len(show) < n:
                section.lines[-1] += f"   ({len(show)} of {n} sections{between})"
        fuselages = list(self.airplane.fuselages)
        for fuselage, name in zip(fuselages, _names(fuselages, "fuselages")):
            widest = max((max(_f(x.width), _f(x.height)) for x in fuselage.xsecs), default=0.0)
            length = _f(fuselage.length())
            self.data["sizes"][name] = {"length": length, "widest": widest}
            section.lines.append(f"  {name}: length {_mm(length)}, widest {_mm(widest)}")
        return section

    def _geometry_findings(self) -> _Printed:
        section = _Printed("Worth a look")
        for k, (wing, g) in enumerate(zip(self._wings, self._geometry)):
            chords, s, sizes = g["chords"], g["s"], g["sizes"]
            n = len(chords)
            tolerance = _RESOLUTION * max(_f(chords.max()), 1e-12)
            name = self._wing_names[k]
            raw: list[tuple[int, Finding]] = []  # (section, finding) at each place: one per kind is kept below
            root, tip = int(onp.argmin(s)), int(onp.argmax(s))

            def at(i: int) -> str:
                return "at its root" if i == root else "at its tip" if i == tip else f"at {_y(s[i])} mm from the root"

            def between(a: int, b: int) -> str:  # Two places along the span, inner first
                start = "the root" if a == root else f"{_y(s[a])}" + (" mm" if b == tip else "")
                end = "the tip" if b == tip else f"{_y(s[b])} mm"
                return f"from {start} to {end}" + ("" if a == root or b == tip else " from the root")

            def add(i: int, check: _ReviewCheck, amount: float, unit, what: str, size: float, **data: Any) -> None:
                """A finding at cross-section i (or between `xsecs`), with its numbers [m] in `data`."""
                where = {"wing": k, "path": self._wing_paths[k], "xsecs": [int(i)]}
                raw.append((i, Finding(name, check, what, amount, unit, size, {**where, **data})))

            for i, z in enumerate(sizes):
                c = chords[i]
                if z["crossing"] is not None:
                    depth, x_deepest, start, end = z["crossing"]
                    add(i, "sides cross", 1e3 * c * depth, "mm", f"the airfoil's sides cross {at(i)}: "
                        f"from {start:.0%} to {end:.0%} of the chord the lower side is above the upper, by up to "
                        f"{_mm(c * depth)} mm at {x_deepest:.0%}", depth, depth=c * depth, x_over_c=[start, end],
                        deepest_x_over_c=x_deepest)  # fmt: skip
                if z["nose_ratio"] < _SHARP:
                    add(i, "sharp nose", 1e3 * z["nose"], "mm", f"a sharp nose {at(i)}: radius {_mm(z['nose'])} mm, "
                        f"{z['nose_ratio']:.0%} of a NACA airfoil's of the same thickness, sharper than {_RARE} of the "
                        f"{_DATABASE} airfoils of the database", (1 - z["nose_ratio"]) * _NACA_NOSE * z["t_over_c"] ** 2,
                        nose_radius=z["nose"], naca_nose_radius=c * _NACA_NOSE * z["t_over_c"] ** 2)  # fmt: skip
                for side, (depth, start, end) in z["waves"].items():
                    if depth > _WAVE[side]:
                        add(i, "wavy side", 1e3 * c * depth, "mm", f"a wave in the {side} side {at(i)}, from {start:.0%} to "
                            f"{end:.0%} of the chord: {_mm(c * depth)} mm deep, deeper than in {_RARE} of the "
                            f"{_DATABASE} airfoils of the database", depth, side=side, depth=c * depth,
                            x_over_c=[start, end])  # fmt: skip
            # The chords along the span: one larger than the wing's span is surely wrong, as a length in the wrong unit
            span = g["numbers"]["span"]
            for i in range(n - 1):
                inner, outer = (i, i + 1) if s[i + 1] > s[i] else (i + 1, i)
                if chords[outer] - chords[inner] > tolerance:
                    beyond = chords[outer] > span
                    add(outer, "chord beyond the span" if beyond else "chord grows outboard", 1e3 * (chords[outer] - chords[inner]), "mm",
                        f"the chord grows outboard{f' to more than the span of {_mm(span)} mm' if beyond else ''}: "
                        f"{_mm(chords[inner])} mm {at(inner)}, {_mm(chords[outer])} mm {at(outer)}", (chords[outer] - chords[inner]) / chords[outer],
                        xsecs=[inner, outer], chords=[float(chords[inner]), float(chords[outer])], span=span)  # fmt: skip
            # Necks, by the analyses' rule (`airfoil_stack._necks()`): the thickness of each cross-section is its chord
            # times the largest thickness of the Kulfan shape that the analyses give NeuralFoil
            largest = [z["largest"] for z in sizes]
            ys = onp.array([_f(x.xyz_le[1]) for x in wing.xsecs])
            has_span = [wing._section_has_span(i) for i in range(n - 1)]
            for neck in _necks(chords, ys, chords * onp.array(largest), has_span, bool(wing.symmetric)):
                i = min(neck.station, key=lambda k: chords[k])
                beside = min(neck.before, neck.after)
                add(i, "almost no chord", 1e3 * neck.chord, "mm", f"almost no chord {at(i)}: {_mm(neck.chord)} mm, where "
                    f"the wing beside it is {_mm(beside)} mm thick", 1 - neck.chord / beside if beside > 0 else 1.0,
                    chord=float(neck.chord), thickness_beside=float(beside))  # fmt: skip
            # A pinched chord, for a mark in the table of sizes (no finding: sound wings have it too): along the span,
            # below the least concave curve over it (by the same hull as a side's waves), where it falls ever faster and
            # then slower again, an S: inboard of its deepest place, it is not convex from the bend before (the hull's
            # point, or the root) on. A chord that falls fast and then slower all along (convex), as a straight inboard
            # trailing edge makes it, lies below that curve by design. Each part of the wing between bends of its
            # dihedral on its own, where a winglet's blend falls fast. How far a chord lies below doesn't depend on how
            # many sections the wing has.
            order = onp.argsort(s, kind="stable")
            yz = g["quarter"][order][:, 1:]
            bends = [0, *(j for j in range(1, n - 1) if _off_line(s[order], yz, j) > tolerance), n - 1]
            for p, q in zip(bends[:-1], bends[1:]):
                xs, cs = s[order][p : q + 1], chords[order][p : q + 1]
                hull = _upper_hull(xs, cs)
                for a, b in zip(hull[:-1], hull[1:]):
                    if b - a < 2:
                        continue
                    line = cs[a] + (cs[b] - cs[a]) * (xs[a + 1 : b] - xs[a]) / (xs[b] - xs[a])
                    m = int(onp.argmax(line - cs[a + 1 : b]))
                    dip = float(line[m] - cs[a + 1 + m])
                    start, deepest = max(a - 1, 0), a + 1 + m
                    lower = _upper_hull(xs[start : b + 1], -cs[start : b + 1])  # The most convex curve under them
                    under = onp.interp(xs[start:deepest], xs[start : b + 1][lower], cs[start : b + 1][lower])
                    j = int(order[p + deepest])
                    if dip > tolerance and onp.max(cs[start:deepest] - under) > tolerance:  # Else convex: not an S
                        g["pinched"][j] = f"pinched: {_mm(dip)} mm narrower than a straight line {between(int(order[p + a]), int(order[p + b]))}"
                        g["pinch_depth"][j] = dip
                        g["flagged"].add(j)
            # Hinge lines: a bend in the plane of the wing, not that of a break in dihedral
            surfaces: dict[str, list[int]] = {}
            for i, xsec in enumerate(wing.xsecs[:-1]):
                for control in xsec.control_surfaces:
                    surfaces.setdefault(control.name, []).append(i)
            for cs_name, panels in surfaces.items():
                fractions = onp.zeros(n)
                for i in panels:
                    control = next(c for c in wing.xsecs[i].control_surfaces if c.name == cs_name)
                    fractions[i] = fractions[i + 1] = _f(control.hinge_point)
                points = onp.asarray(wing._compute_points(fractions), dtype=float)
                for i in range(1, n - 1):
                    if not (i - 1 in panels and i in panels):
                        continue
                    u, v = points[i] - points[i - 1], points[i + 1] - points[i]
                    sweep = [onp.degrees(onp.arctan2(w[0], onp.hypot(w[1], w[2]))) for w in (u, v)]
                    bend = abs(sweep[1] - sweep[0])
                    if onp.radians(bend) * min(onp.linalg.norm(u), onp.linalg.norm(v)) > tolerance:
                        add(i, "hinge bends", bend, "deg", f"the hinge line of {cs_name} bends {bend:.1f} deg in the "
                            f"wing's plane {at(i)}: it can't be one straight hinge", onp.radians(bend), surface=cs_name,
                            bend_deg=float(bend))  # fmt: skip
            # One finding per kind: the worst place, and how many others
            for check in dict.fromkeys(f.check for _, f in raw):
                places = [(i, f) for i, f in raw if f.check == check]
                i, worst = max(places, key=lambda p: p[1].size)
                g["flagged"].add(i)
                # Every place of this kind: cross-sections, or pairs of them
                worst = replace(worst, data={**worst.data, "places": [f.data["xsecs"] for _, f in places]})
                if len(places) > 1:
                    others = "all sections" if len(places) == n else f"{len(places)} places"
                    worst = replace(worst, what=f"{worst.what} (the worst of {others})")
                section.findings.append(worst)
        # The references of all coefficients, by default of a first wing that is smaller than another (the analyses'
        # rule, `Airplane._small_first_wing()`): the CL of a tail's area
        if self._small_first is not None:
            keys, largest = self._small_first
            units = {"s_ref": ("m^2", lambda v: f"{v:.4g}"), "c_ref": ("mm", _mm), "b_ref": ("mm", _mm)}
            given = ", ".join(f"{key} {units[key][1](_f(getattr(self.airplane, key)))} {units[key][0]}" for key in keys)
            first, other = self._wing_names[0], self._wing_names[largest]
            area, first_area = self._geometry[largest]["numbers"]["area"], self._geometry[0]["numbers"]["area"]
            names = [w.name for w in self._wings]
            cure = (f"Give `main_wing={names[largest]!r}` to refer them to it" if names.count(names[largest]) == 1 else
                    "Give each wing a name of its own, and the largest as `main_wing`")  # fmt: skip
            section.findings.append(Finding(self.airplane.name or "Airplane", "references",
                                            f"the coefficients refer to the first wing, {first} ({given}), but {other} is "
                                            f"larger: {area:.4g} m^2. {cure}.", 1e6 * area, "mm^2", size=1 - first_area / area,
                                            data={"wing": 0, "path": self._wing_paths[0], "largest_wing": largest,
                                                  "largest_path": self._wing_paths[largest], "areas": [first_area, area],
                                                  "defaults": list(keys)}))  # fmt: skip
        # Volumes are spaces that the air never sees: one outside the skin is in the air, and no analysis counts its drag.
        # The parts of a wing's structure are `mfg.check()`'s to judge, by their kinds, against their wing (a rib's jig
        # tabs reach down to the building board, and come off before covering): those that a structure builds, which are
        # not built here, and those of its kinds hung in a wing. The others' points at once, in one call.
        from aerosandbox.geometry.parts import Volume

        volumes = [v for v in self.airplane._placed().parts if isinstance(v, Volume) and not self._of_structure(v)]
        meshes = [onp.asarray(v.mesh()[0], dtype=float) for v in volumes]
        distances = onp.split(onp.asarray(self.airplane.signed_distance(onp.concatenate(meshes)), dtype=float),
                              onp.cumsum([len(m) for m in meshes])[:-1]) if meshes else []  # fmt: skip
        for volume, points, distance in zip(volumes, meshes, distances):
            out_by = _f(onp.max(distance))
            size = _f(onp.ptp(points, axis=0).max())
            if out_by > _RESOLUTION * size:
                section.findings.append(Finding(volume.name, "outside the skin", f"out of the skin by {_mm(out_by)} mm, in "
                                                f"the air, where no analysis counts its drag", 1e3 * out_by, "mm",
                                                size=out_by / size, data={"path": self._path(volume),
                                                                          "out_by": out_by}))  # fmt: skip
        return section

    ### The analyses
    def _run(self, analysis: Callable[..., Any], airplane: "Airplane", op_point: "OperatingPoint", rates: bool,
             beta: bool = True) -> dict:  # fmt: skip
        return _made_about_reference(analysis, airplane, op_point).run_with_stability_derivatives(  # About the CG
            alpha=True, beta=beta, p=rates, q=rates, r=rates
        )

    def _at_lift(self, analysis: Callable[..., Any], about: Callable[[onp.ndarray], "Airplane"], op: "OperatingPoint",
                 target: onp.ndarray) -> tuple[dict[str, onp.ndarray], onp.ndarray]:  # fmt: skip
        """
        The analysis at the angles of attack at which it gives the lift `target` in each state: Newton steps with its
        CLa, from a first run without the derivatives by sideslip, each later one only of the states that are still off.
        `about(index)` is the airplane about the centers of gravity of these states.
        """
        m = len(target)
        alpha = onp.broadcast_to(onp.asarray(op.alpha_deg, dtype=float), (m,)).copy()
        everything = onp.arange(m)
        out = _arrays(self._run(analysis, about(everything), op, rates=False, beta=False), m)
        done = onp.zeros(m, dtype=bool)  # With all derivatives, at their last angle
        for _ in range(2):
            miss = target - out["CL"]
            slope = onp.radians(out["CLa"])  # Per degree
            step = onp.isfinite(miss) & (onp.abs(miss) > _CL_TOLERANCE) & (slope > 0)  # Not past stall
            todo = step | ~done
            if not todo.any():
                break
            alpha[step] += miss[step] / slope[step]
            index = onp.flatnonzero(todo)
            moved = op._map_inputs(lambda x: x[index])
            moved.alpha_deg = alpha[index]
            r = _arrays(self._run(analysis, about(index), moved, rates=False), len(index))
            for key, value in r.items():
                out.setdefault(key, onp.full((m, *value.shape[1:]), onp.nan))[index] = value
            done[index] = True
        return out, alpha

    def _secant(self, analysis: Callable[..., Any], about: Callable[[onp.ndarray], "Airplane"], op: "OperatingPoint",
                alpha: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray]:  # fmt: skip
        """
        The static margin over +-`_ALPHA_STEP_DEG` of angle of attack about each state's center of gravity, as
        `Trim.get_static_margin()` takes it: -(Cm(alpha + step) - Cm(alpha - step)) / (CL(alpha + step) -
        CL(alpha - step)), at the angles `alpha` of this analysis, both in one run of all states; and CL(alpha + step).
        """
        n = len(alpha)
        index = onp.concatenate([onp.arange(n), onp.arange(n)])
        moved = op._map_inputs(lambda x: x[index])
        moved.alpha_deg = onp.concatenate([alpha - _ALPHA_STEP_DEG, alpha + _ALPHA_STEP_DEG])
        out = _arrays(_made_about_reference(analysis, about(index), moved).run(), 2 * n)
        return -(out["Cm"][n:] - out["Cm"][:n]) / (out["CL"][n:] - out["CL"][:n]), out["CL"][n:]

    def _second_opinion(self) -> _Printed | None:
        if self.op_point is None:
            return None
        states = self.states
        assert states is not None and states.op_point is not None
        n, op_n, mass_n = states.n, states.op_point, states.mass_props
        airplane = self.airplane
        if mass_n is None:  # About `airplane.xyz_ref`, which is not a center of gravity: no stability is judged
            assert states.xyz_ref is not None
            cgs = states.xyz_ref
        else:  # Each analysis about the center of gravity of each state, in one run
            cgs = onp.stack([mass_n.x_cg, mass_n.y_cg, mass_n.z_cg], axis=-1)
        self._cgs = cgs
        about = self._airplane_at
        names = self.names
        first = names[0]
        results: dict[str, dict[str, onp.ndarray]] = {}
        errors: dict[str, Exception] = {}
        for i, (analysis, name) in enumerate(zip(self.analyses, names)):
            start = time.perf_counter()
            try:
                if i == 0:  # (The modes differentiate it themselves)
                    run = self._run(analysis, about(onp.arange(n)), op_n, rates=False)
                    alpha = onp.broadcast_to(onp.asarray(op_n.alpha_deg, dtype=float), (n,))
                    self._components = run.get("wing_aero_components")
                    r = _arrays(run, n)
                else:
                    r, alpha = self._at_lift(analysis, about, op_n, results[first]["CL"])
                if mass_n is not None:
                    from aerosandbox.dynamics.flight_dynamics.trim import _past_maximum_lift

                    r["secant"], r["lift_above"] = self._secant(analysis, about, op_n, onp.asarray(alpha, dtype=float))
                    r["past_stall"] = _past_maximum_lift(r["lift_above"], r["CL"])
            except Exception as error:  # Said in the section, and warned of
                errors[name] = error
                self.errors[name] = f"{type(error).__name__}: {error}"
                _failed("Second opinion", error, f"{name} (in the design review's second opinion)", f"{name}'s column is missing")
                if i == 0:
                    break
                continue
            finally:
                self.seconds[name] = time.perf_counter() - start
            results[name] = {"alpha": onp.array(alpha, dtype=float), **r}
        section = _Printed("Second opinion")
        for name, error in errors.items():
            section.lines.append(f"  {name} failed, so its column is missing: {type(error).__name__}: {str(error)[:100]}")
        if first in errors:
            section.title = f"Second opinion: not shown, since the first analysis, {first}, failed"
            return section
        names = [name for name in names if name in results]
        self._first, self._first_names = results[first], names
        c_ref = _f(airplane.c_ref)
        nan = onp.full(n, onp.nan)
        judged = mass_n is not None
        margin = "static margin" if judged else "neutral point"
        values = {name: {
            "alpha [deg]": results[name]["alpha"],
            "CL": results[name].get("CL", nan),
            # The lattice's drag is induced only: left out
            "CD": nan if _is_of(self.analyses[self.names.index(name)], VortexLatticeMethod) else results[name].get("CD", nan),
            "Cm": results[name].get("Cm", nan),
            margin: (results[name].get("x_np", nan) - cgs[:, 0]) / c_ref if judged else results[name].get("x_np", nan),
            _SECANT: results[name].get("secant", nan),
            "Cn_beta": results[name].get("Cnb", nan),
            "Cl_beta": results[name].get("Clb", nan),
        } for name in names}  # fmt: skip
        # As data, by the keys of the analyses' results, in the shape of the batch
        keys = {"alpha_deg": "alpha [deg]", "CL": "CL", "CD": "CD", "Cm": "Cm", "x_np": None, "static_margin": margin,
                "static_margin_secant": _SECANT, "Cnb": "Cn_beta", "Clb": "Cl_beta"}  # fmt: skip
        stacked = {key: onp.array([results[name].get("x_np", nan) if own is None else values[name][own] for name in names])
                   for key, own in keys.items()}  # fmt: skip

        def given(name: str, key: str) -> bool:  # Else None: not computed
            if key == "CD" and _is_of(self.analyses[self.names.index(name)], VortexLatticeMethod):
                return False
            own = {"alpha_deg": "alpha", "static_margin": "x_np", "static_margin_secant": "secant"}.get(key, key)
            return (judged or key != "static_margin") and own in results[name]

        for j, name in enumerate(names):
            row = {key: self._shaped(stacked[key][j]) if given(name, key) else None for key in keys}
            confidence = results[name].get("analysis_confidence")
            row["analysis_confidence"] = None if confidence is None else self._shaped(confidence)
            past = results[name].get("past_stall")
            row["static_margin_secant_past_stall"] = None if past is None else self._shaped(past)
            self.data["analyses"][name] = row
        for name in names:  # The table leaves out the margins over +-2 degrees that include the stall
            if "past_stall" in results[name]:
                values[name][_SECANT] = onp.where(results[name]["past_stall"], onp.nan, values[name][_SECANT])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # All-NaN states
            self.data["spread"] = {key: self._shaped(onp.nanmax(v, axis=0) - onp.nanmin(v, axis=0))
                                   if any(given(name, key) for name in names) else None for key, v in stacked.items()}  # fmt: skip
        forms = {"alpha [deg]": "{:.2f}", "CL": "{:.3f}", "CD": "{:.4f}", "Cm": "{:.4f}", "static margin": "{:.1%}",
                 _SECANT: "{:.1%}", "Cn_beta": "{:.4f}", "Cl_beta": "{:.4f}"}  # fmt: skip
        secant_note, is_shown = self._secant_note(names, values, results) if judged else ("", False)
        if not is_shown:  # Shown only where the two decide differently
            del forms[_SECANT]
        if not judged:  # In mm, as the table shows it
            forms = {(margin if k == "static margin" else k): v for k, v in forms.items()}
            forms[margin] = "{:.1f}"
            values = {name: {k: 1e3 * v if k == margin else v for k, v in row.items()} for name, row in values.items()}
        labels = {"static margin": "static margin, of c_ref", _SECANT: f"{_SECANT}, of c_ref",
                  "neutral point": "neutral point x [mm]"}  # fmt: skip
        # Which way is worse: more drag, less margin and Cn_beta, a less negative Cl_beta; the others a range only
        worse = {"CD": 1, "static margin": -1, _SECANT: -1, "Cn_beta": -1, "Cl_beta": 1}
        what = (f"each analysis at the lift that {first} gives at alpha {_f(op_n.alpha_deg):.2f} deg" if n == 1
                else f"each analysis at the lift that {first} gives in each state; the worst state first")  # fmt: skip
        if judged:
            section.title = f"Second opinion, about the CG: {what}"
        else:
            xyz = ", ".join(_mm(v) for v in cgs[0])
            section.title = f"Second opinion, about xyz_ref = ({xyz}) mm (no mass_props: no stability judged): {what}"
        table: list[tuple[str, ...]] = [("", *names, "spread" if n == 1 else "worst at")]
        notes = []
        for key, form in forms.items():
            data = onp.array([values[name][key] for name in names])  # (analyses, states)
            if n == 1:
                column = data[:, 0]
                cells = ["-" if onp.isnan(v) else form.format(v) for v in column]
                finite = column[onp.isfinite(column)]
                largest = onp.max(onp.abs(finite)) if len(finite) else 0.0
                if len(finite) < 2 or key in ("CL", "Cm"):
                    last = ""
                elif key in ("static margin", _SECANT):
                    last = f"{100 * (finite.max() - finite.min()):.1f} pt"  # Of c_ref: a margin's spread in its own unit
                elif key == "alpha [deg]":
                    last = f"{finite.max() - finite.min():.2f} deg"
                elif key == "neutral point":
                    last = f"{finite.max() - finite.min():.1f} mm"
                else:
                    last = f"{(finite.max() - finite.min()) / largest:.0%}" if largest > 0 else ""
            else:
                cells, at = [], []
                for row in data:
                    if not onp.isfinite(row).any():
                        cells.append("-")
                        continue
                    lo, hi = onp.nanmin(row), onp.nanmax(row)
                    if key in worse:
                        # The worst; of states equal but for rounding (as the same force about two CGs), the first
                        w = int(onp.nanargmax(worse[key] * onp.array([float(f"{v:.12g}") for v in row])))
                        cells.append(f"{form.format(row[w]).rstrip('%')} to {form.format(hi if worse[key] < 0 else lo)}")
                        at.append(states.short[w])
                    else:
                        cells.append(f"{form.format(lo).rstrip('%')} to {form.format(hi)}")
                last = "; ".join(dict.fromkeys(at))
            if key == "CD":  # The lattice's drag is induced only
                cells = ["induced only" if _is_of(self.analyses[self.names.index(name)], VortexLatticeMethod) else c
                         for name, c in zip(names, cells)]  # fmt: skip
            table.append((f"  {labels.get(key, key)}", *cells, last))
            if judged and key in ("static margin", "Cn_beta", "Cl_beta"):
                found, note = self._judge(key, form, names, data, results)
                section.findings += found
                notes += [note] if note else []
        widths = [max(len(r[k]) for r in table) for k in range(len(table[0]))]
        section.lines += ["  ".join(v.ljust(w) if k == 0 else v.rjust(w) for k, (v, w) in enumerate(zip(r, widths))).rstrip()
                          for r in table]  # fmt: skip
        section.lines += notes + ([secant_note] if secant_note else [])
        confidence = results[first].get("analysis_confidence")
        if confidence is not None and onp.isfinite(onp.nanmin(confidence)):
            self.data["least_confidence"] = {"value": float(onp.nanmin(confidence))}  # And where, by `_least_confident()`
            section.lines.append(f"  NeuralFoil's least confidence in its results ({first}): {onp.nanmin(confidence):.2f}"
                                 + self._least_confident())  # fmt: skip
        # Trimmed as far as the analyses tell: each moment of the first, with that of a Trim's thrust and less what the
        # steady rotation needs (as in a turn: omega x (I omega), as `Trim` balances it), no larger than their spread (and
        # than the table shows)
        need = self._rotation_moments() - self._thrust_moments() if judged else onp.zeros((3, n))
        excess = []  # Of each axis: how many times beyond its spread; the moment less the need; the spread
        for k, key in enumerate(("Cl", "Cm", "Cn")):
            c = onp.array([results[name].get(key, nan) for name in names])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # All-NaN states
                spread = onp.nan_to_num(onp.nanmax(c, axis=0) - onp.nanmin(c, axis=0))
            off = c[0] - need[k]
            excess.append((onp.nan_to_num(onp.abs(off) / onp.maximum(spread, _CM_DIGIT)), off, spread))
        axis = onp.argmax([e[0] for e in excess], axis=0)  # The worst, in each state
        states_n = onp.arange(n)
        ratio, off, spread = (onp.array([e[i] for e in excess])[axis, states_n] for i in range(3))
        self._untrimmed = (ratio > 1, onp.array(["Cl", "Cm", "Cn"])[axis], off, spread)
        if judged:  # About the centers of gravity
            self.data["not_trimmed"] = self._shaped(self._untrimmed[0])
        return section

    def _secant_note(self, names: list[str], values: dict, results: dict) -> tuple[str, bool]:
        """
        The line under the table where the static margin over +-2 degrees and the local one decide differently in some
        state, by some analysis (see `_decide_differently()`): where they differ most, and what to do; and where the
        upper end of the range is past the maximum lift (`values` leave those out); else "". And whether its row shows.
        """
        states = self.states
        assert states is not None
        past = onp.array([results[name].get("past_stall", onp.zeros(states.n, dtype=bool)) for name in names])
        stall = ""
        if past.any():
            k, w = onp.unravel_index(int(onp.argmax(past)), past.shape)
            count = int(past[k].sum())
            more = "" if count == 1 else f" (and {count - 1} more states)"
            where = "The" if states.n == 1 else f"At {states.short[w]}{more}, the"
            lifts = f"CL {results[names[k]]['lift_above'][w]:.3f} at +2°, {results[names[k]]['CL'][w]:.3f} as given"
            stall = (f"{where} upper end is past the maximum lift ({names[k]}: {lifts}): the {_SECANT} leaves it "
                     "out.")  # fmt: skip
        local, secant = (onp.array([values[name][key] for name in names]) for key in ("static margin", _SECANT))
        differ = _decide_differently(local, secant)
        if not differ.any():
            return (f"  {stall}" if stall else ""), False
        gap = onp.where(differ, onp.abs(secant - local), -1.0)
        k, w = onp.unravel_index(int(onp.argmax(gap)), gap.shape)
        where = "" if states.n == 1 else f" at {states.short[w]}"
        return (f"  The {_SECANT} differs from the local one: {secant[k, w]:.1%} against {local[k, w]:.1%}{where} "
                f"({names[k]}): the curves of lift and moment bend within ±2° there, and the modes take the local "
                "slopes. In an optimization, hold `trim.get_static_margin(alpha_step_deg=2)`; a trip (`xtr_upper=`, "
                "`xtr_lower=`) shows whether transition is the cause."
                + (f" {stall}" if stall else "")), True  # fmt: skip

    def _rotation_moments(self) -> onp.ndarray:
        """
        The moments (3, n), as coefficients Cl, Cm, Cn, that the steady rotation of each state needs about its center of
        gravity, omega x (I omega) in body axes, as `Trim` balances them: 0 without rates.
        """
        states = self.states
        assert states is not None and states.op_point is not None and states.mass_props is not None
        op, mass = states.op_point, states.mass_props
        p, q, r = (onp.broadcast_to(onp.asarray(x, dtype=float), (states.n,)) for x in (op.p, op.q, op.r))
        H_x = mass.Ixx * p - mass.Ixy * q + mass.Ixz * r
        H_y = -mass.Ixy * p + mass.Iyy * q - mass.Iyz * r
        H_z = mass.Ixz * p - mass.Iyz * q + mass.Izz * r
        qS = onp.asarray(op.dynamic_pressure(), dtype=float) * _f(self.airplane.s_ref)
        b, c = _f(self.airplane.b_ref), _f(self.airplane.c_ref)
        return onp.array([(q * H_z - r * H_y) / (qS * b), (r * H_x - p * H_z) / (qS * c), (p * H_y - q * H_x) / (qS * b)])

    def _thrust_moments(self) -> onp.ndarray:
        """
        The moments (3, n), as coefficients Cl, Cm, Cn, of the thrust of the `propulsors` of the `Trim` whose op_point this
        is, about its center of gravity, which the analyses don't see: 0 without, or where the op_point, the airplane's
        propulsors, or the mass or center of gravity are not those of the trim.
        """
        states = self.states
        assert states is not None and states.op_point is not None and self.op_point is not None
        moment = self.op_point._get_thrust_moment(self.airplane, self.mass_props)
        if moment is None:
            return onp.zeros((3, states.n))
        M = [onp.broadcast_to(onp.asarray(m, dtype=float), states.shape).reshape(states.n) for m in moment]
        qS = onp.asarray(states.op_point.dynamic_pressure(), dtype=float) * _f(self.airplane.s_ref)
        b, c = _f(self.airplane.b_ref), _f(self.airplane.c_ref)
        return onp.array([M[0] / (qS * b), M[1] / (qS * c), M[2] / (qS * b)])

    def _airplane_at(self, index: onp.ndarray) -> "Airplane":
        """
        The airplane in these states: about their centers of gravity (`self._cgs`: [x, y, z] of arrays, a batch of
        points), with their deflections where the airplane has a batch of them.
        """
        states = self.states
        assert states is not None
        one_point = all(onp.ndim(v) == 0 for v in _xyz_of(self.airplane.xyz_ref))
        if self.mass_props is None and one_point and not states.deflections:
            return self.airplane
        if states.deflections:
            moved = self.airplane._with_deflections({i: d[index] for i, d in states.deflections.items()})
        else:
            moved = copy.copy(self.airplane)
        moved.xyz_ref = [self._cgs[index, 0], self._cgs[index, 1], self._cgs[index, 2]]
        return moved

    def _least_confident(self) -> str:
        """Where NeuralFoil's confidence is least, by the first analysis's strips: the wing's section beside it."""
        components, states = self._components, self.states
        if not isinstance(components, list) or not hasattr(self, "_geometry") or states is None:
            return ""
        least = None  # (confidence, wing, section, state)
        for k, (component, g) in enumerate(zip(components, self._geometry)):
            strips = getattr(component, "_sectional_analysis_confidences", None)
            if not strips:
                continue
            confidence = onp.reshape(onp.asarray(component.strip_analysis_confidences, dtype=float), (-1, len(strips)))
            positions = onp.reshape(onp.asarray(component.strip_positions, dtype=float), (-1, len(strips), 3))
            state, strip = onp.unravel_index(int(onp.nanargmin(confidence)), confidence.shape)
            if least is not None and not confidence[state, strip] < least[0]:
                continue
            point = positions[state, strip] + self._cgs[min(state, states.n - 1)]
            mirrored = onp.abs(g["quarter"][:, 1]) if self._wings[k].symmetric else g["quarter"][:, 1]
            sections = onp.column_stack([g["quarter"][:, 0], mirrored, g["quarter"][:, 2]])
            point[1] = abs(point[1]) if self._wings[k].symmetric else point[1]
            i = int(onp.argmin(onp.linalg.norm(sections - point, axis=1)))
            least = (confidence[state, strip], k, i, int(state))
        if least is None:
            return ""
        _, k, i, state = least
        self.data["least_confidence"].update({"wing": k, "path": self._wing_paths[k], "xsecs": [i],
                                               "states": [self._index(min(state, states.n - 1))]})  # fmt: skip
        s, name = self._geometry[k]["s"], self._wing_names[k]
        where = (f"at the {name}'s root" if s[i] == s.min() else f"at the {name}'s tip" if s[i] == s.max() else
                 f"on the {name} at {_y(s[i])} mm from the root")  # fmt: skip
        return f", {where}" + (f", at {states.short[state]}" if states.n > 1 else "")

    def _judge(self, key: str, form: str, names: list[str], data: onp.ndarray, results: dict) -> tuple[list[Finding], str]:
        """
        The stability in one axis, about the center of gravity, as the table shows it: "unstable" where all analyses give
        it the unstable sign, with those states, the worst first; "analyses disagree" where they differ in its sign: on
        the static margin always, and on Cn_beta where one part of the airplane adds more to it, by the first analysis,
        than the whole is by any analysis, so that its sign comes from a balance of parts, which the analyses see
        differently. Else a note of the table: they differ in the sign of a small number, such as the Cn_beta of a wing
        without a fin, or any Cl_beta, which an aerobatic airplane wants near zero.
        """
        states = self.states
        assert states is not None and states.op_point is not None
        n = states.n
        coefficient, axis, sign = {"static margin": ("Cma", "pitch", -1), "Cn_beta": ("Cnb", "yaw", -1),
                                   "Cl_beta": ("Clb", "roll by sideslip", 1)}[key]  # fmt: skip
        part = self.airplane.name or "Airplane"
        shown = onp.array([[float(form.format(v).rstrip("%")) if onp.isfinite(v) else onp.nan for v in row] for row in data])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # All-NaN states
            lo, hi = onp.nanmin(shown, axis=0), onp.nanmax(shown, axis=0)
        found: list[Finding] = []

        signed = "{:+.3f}" if key == "Cl_beta" else form.replace("{:", "{:+")  # The sign is the point
        own = {"static margin": "static_margin", "Cn_beta": "Cnb", "Cl_beta": "Clb"}[key]  # Its key in the data

        def said(state: int) -> str:
            numbers = [signed.format(v) for v in data[:, state] if onp.isfinite(v)]
            return numbers[0] if len(numbers) == 1 else f"{', '.join(numbers[:-1])} and {numbers[-1]}"

        unstable = hi < 0 if sign < 0 else lo > 0
        if unstable.any():
            order = onp.flatnonzero(unstable)[onp.argsort(-sign * data[0, unstable], kind="stable")]
            w = int(order[0])
            count = len(order)
            by = {1: names[0], 2: "both analyses", 3: "all three analyses"}.get(len(names), f"all {len(names)} analyses")
            if n == 1:
                where = ""
            elif count == n:
                where = f" in all {n} states, the worst at {states.names[w]}"
            else:
                listed = "; ".join(states.short[i] for i in order[:3]) + (f"; and {count - 3} more" if count > 3 else "")
                where = f" in {count} of {n} states, the worst first: {listed}. At the first"
            if key == "Cl_beta":  # Little of it depends on where the CG is
                what = f"rolls toward the wind in a sideslip, by {by} (no dihedral effect){where}: {key} {said(w)}"
            else:
                what = f"unstable in {axis} by {by}{where}: {key} {said(w)} about the CG at x = {_mm(self._cgs[w, 0])} mm"
            found.append(Finding(part, "unstable", what, float(data[0, w]), "", abs(float(data[0, w])), {
                "key": own, "states": [self._index(int(i)) for i in order],
                "values": {name: float(v) for name, v in zip(names, data[:, w])}}))  # fmt: skip
        differ = (lo < 0) & (hi > 0)
        if not differ.any():
            return found, ""
        spreads = onp.nanmax(data, axis=0) - onp.nanmin(data, axis=0)
        order = onp.flatnonzero(differ)[onp.argsort(-spreads[differ], kind="stable")]  # The widest spread first
        state = int(order[0])
        where = "" if n == 1 else f" at {states.names[state]}"
        count = "" if differ.sum() in (1, n) else f" (in {differ.sum()} of {n} states)"
        if key == "Cl_beta":
            return found, f"  {key}: the analyses differ in its sign{where}{count}"
        listed = ", ".join(f"{name} {signed.format(v)}" for name, v in zip(names, data[:, state]) if onp.isfinite(v))
        what = f"{key}{where}: the analyses differ in its sign, so on whether it is stable in {axis} ({listed}){count}"
        extra: dict[str, Any] = {}  # The part that adds most, for Cn_beta
        if key != "static margin":
            biggest = self._largest_part(coefficient, state, results[names[0]])
            if biggest is None or not abs(biggest[0]) > onp.nanmax(onp.abs(data[:, state])):
                return found, f"  {key}: the analyses differ in its sign{where}{count}"
            what += f"; the {biggest[1]} alone adds {biggest[0]:+.4f}"
            extra = {"part": biggest[1], "part_adds": float(biggest[0])}
        found.append(Finding(part, "analyses disagree", what, float(spreads[state]), "", float(spreads[state]), {
            "key": own, "states": [self._index(int(i)) for i in order],
            "values": {name: float(v) for name, v in zip(names, data[:, state])},
            **extra}))  # fmt: skip
        return found, ""

    def _largest_part(self, coefficient: str, state: int, own: dict) -> tuple[float, str] | None:
        """What the part that adds most to a coefficient adds, by the first analysis without it, and the part's name."""
        from aerosandbox.geometry.airplane import Airplane

        states, airplane = self.states, self._airplane_at(onp.array([state]))
        assert states is not None and states.op_point is not None
        one = states.op_point._map_inputs(lambda x: x[state : state + 1])
        wings, fuselages = list(airplane.wings), list(airplane.fuselages)
        adds = []
        for part, name in zip([*wings, *fuselages], [*_names(wings, "wings"), *_names(fuselages, "fuselages")]):
            kept = [w for w in wings if w is not part]
            if not kept:  # The analyses need a wing
                continue
            without = Airplane(name=airplane.name, xyz_ref=self._cgs[state], s_ref=airplane.s_ref, c_ref=airplane.c_ref,
                               b_ref=airplane.b_ref, wings=kept, fuselages=[f for f in fuselages if f is not part])  # fmt: skip
            adds.append((own[coefficient][state] - _f(self._run(self.analyses[0], without, one, rates=False)[coefficient]), name))
        return max(adds, key=lambda a: abs(a[0]), default=None)

    def _throw(self) -> _Printed | None:
        """
        How far each control surface with `deflection_limits_deg` can still move from its deflection, on either side, in
        each state (the airplane's deflections, as a `Trim` sets them), its hinge with the others on it; "needs more throw
        than it has" where it is beyond a limit by more than the text shows, by the rule of `Trim`'s warning. Of a name on
        several wings, the side with the least throw left; one finding for each hinge (and those that share a surface
        with it).
        """
        from aerosandbox.dynamics.flight_dynamics.trim import (_THROW_DIGIT, _by_hinges, _limited_sides, _on_its_hinge,
                                                            _throw_left)

        limited = _limited_sides(self.airplane)
        if not limited:
            return None
        sides = [about for about, _ in limited]
        states = self.states
        values = [onp.asarray(x, dtype=float) for _, side in limited for x in side]
        shape = onp.broadcast_shapes(*[v.shape for v in values])
        by_state = states is not None and onp.broadcast_shapes(shape, states.shape) == states.shape
        if by_state:  # The airplane's deflections, in the states of `op_point` and `mass_props`
            assert states is not None
            shape, names = states.shape, states.short
            values = [onp.broadcast_to(v, shape) for v in values]
        else:
            names = [f"state {i}" for i in range(int(onp.prod(shape)))]
        _, throws = _throw_left(sides, *values)
        n = int(onp.prod(shape))
        section = _Printed("Throw [deg]: each control surface's deflection, and how far it can still move to the nearer "
                           "of its deflection_limits_deg")  # fmt: skip

        def shaped(x: onp.ndarray) -> Any:
            x = onp.reshape(x, shape)
            return x.item() if x.ndim == 0 else x

        for name, throw in throws.items():
            left = throw["left"]
            w = int(onp.nanargmin(left)) if onp.isfinite(left).any() else 0
            k = int(throw["side"][w])  # The side with the least throw left: its limits
            own = onp.broadcast_to(values[4 * k], shape).reshape(-1)
            least, greatest = (_f(values[4 * k + i]) for i in (2, 3))
            self.data["throw"][name] = {"deflection_deg": shaped(own), "deflection_limits_deg": (least, greatest),
                                        "left_deg": shaped(left)}  # fmt: skip
            d, where = _on_its_hinge(sides[k], throw["own"][w], throw["deflection"][w], quote=False)
            lo, hi = onp.nanmin(own), onp.nanmax(own)
            deflection = f"{lo:.1f}" if f"{lo:.1f}" == f"{hi:.1f}" else f"{lo:.1f} to {hi:.1f}"
            at = "" if n == 1 or onp.nanmin(left) == onp.nanmax(left) else f" at {names[w]}"
            amount = f"{left[w]:.1f} left" if left[w] >= -_THROW_DIGIT else f"{-left[w]:.1f} beyond"
            section.lines.append(f"  {name}: {deflection}, within {least:.1f} to {greatest:.1f}: {amount}{where}{at}")
        _, of_wings = _throw_left(sides, *values, per_wing=True)
        # One finding for each hinge of a wing (and those that share a surface with it), of its surface nearest a limit
        for left, group, pick in _by_hinges(sides, of_wings, per_wing=True):
            beyond = left < -_THROW_DIGIT
            if not beyond.any():
                continue
            w = int(onp.argmin(left))
            (name, wing), throw = group[pick[w]], of_wings[group[pick[w]]]
            k = int(throw["side"][w])
            least, greatest = (_f(values[4 * k + i]) for i in (2, 3))
            d, where = _on_its_hinge(sides[k], throw["own"][w], throw["deflection"][w], quote=False)
            order = onp.flatnonzero(beyond)[onp.argsort(left[beyond], kind="stable")]
            xsecs = [i for i, x in enumerate(self._wings[wing].xsecs[:-1]) if any(s.name == name for s in x.control_surfaces)]
            count = int(beyond.sum())
            place = "" if n == 1 else f", at {names[w]} (1 of {n} states)"
            if count > 1:  # Where it is farthest, unless it is as far in each
                farthest = "" if onp.ptp(left[beyond]) == 0 else f", the farthest at {names[w]}"
                place = f", in {count} of {n} states{farthest}"
            limit = throw["limit"][w]
            section.findings.append(Finding(
                self._wing_names[wing], "needs more throw than it has",
                f"{name} needs more throw than it has: {d}{where}, beyond its "
                f"{'least' if throw['is_least'][w] else 'greatest'} deflection of {limit:.1f} (deflection_limits_deg){place}",
                -float(left[w]), "deg", -float(left[w]) / (greatest - least),
                {"wing": wing, "path": self._wing_paths[wing], "xsecs": xsecs, "surface": name,
                 "states": [tuple(int(j) for j in onp.unravel_index(i, shape)) for i in order],
                 "deflection_deg": float(throw["deflection"][w]), "limit_deg": float(limit)}))  # fmt: skip
        return section

    def _get_modes(self) -> tuple[dict, dict | None, str]:
        """
        The modes by the first analysis, by the equations of `Trim.linearize()`, at each state as given: its flight path
        angle that of its `Trim` (level where the op_point has none), its bank that of a steady turn at its rates, and
        what no force balances held fixed in body axes, as the thrust is there. Also the phugoid at constant power
        (where the thrust that the flight path needs is positive), and the words of the title. An analysis without
        exact derivatives gives the modes of `get_modes()`, of level flight, from its stability derivatives.
        """
        from aerosandbox.aerodynamics import AVL
        from aerosandbox.dynamics.flight_dynamics.airplane import get_modes
        from aerosandbox.dynamics.flight_dynamics.linearized_flight import _modes_of
        from aerosandbox.dynamics.flight_dynamics.trim import _linearize, _state_of
        from aerosandbox.numpy._unsolved import NoValueYet

        states, first, g = self.states, self._first, 9.81
        assert states is not None and states.op_point is not None and states.mass_props is not None and first is not None
        n, op, mass = states.n, states.op_point, states.mass_props
        analysis, about = self.analyses[0], self._airplane_at(onp.arange(n))
        example = analysis(airplane=about, op_point=op)
        if getattr(example, "_has_exact_derivatives", lambda: not isinstance(example, AVL))():
            assert self.op_point is not None
            angle = self.op_point._get_flight_path_angle_deg()  # That of its `Trim`, if any
            gamma = onp.broadcast_to(onp.asarray(0.0 if angle is None else angle, dtype=float), states.shape).reshape(n).astype(onp.float64)
            # The bank of a steady turn at these rates: they are the turn rate g tan(bank) / V about the vertical
            turn = op.convert_axes(op.p, op.q, op.r, from_axes="body", to_axes="wind")
            speed = onp.asarray(op.velocity, dtype=float)
            bank = onp.degrees(onp.arcsin(onp.clip(speed * turn[2] / (g * np.cosd(gamma)), -1, 1)))
            down = (-np.sind(gamma), np.cosd(gamma) * np.sind(bank), np.cosd(gamma) * np.cosd(bank))
            try:
                A, B = _linearize(about, op, mass, lambda changes, flow: _made_about_reference(analysis, about, flow).run(),
                                  down=down, shape=(n,), g=g)  # fmt: skip
            except NoValueYet:
                pass
            else:
                modes = _modes_of(A, g, op.velocity, first["CD"], first["CL"])
                # At constant power, T = P / V, the thrust along the flight path falls as the speed grows
                thrust = onp.maximum(first["D"] + onp.asarray(mass.mass, dtype=float) * g * np.sind(gamma), 0)
                direction = onp.stack(_state_of(op, down)[:3], axis=-1) / speed[:, None]  # dV / d(u, v, w)
                by_state = onp.concatenate([-(thrust / speed)[:, None] * direction, onp.zeros((n, 5))], axis=-1)
                power = _modes_of(A + B[..., -1:] * by_state[:, None, :], g, op.velocity, first["CD"], first["CL"])

                def angles(values: onp.ndarray) -> str:
                    lo, hi = onp.min(values), onp.max(values)
                    return f"{lo:.3g}" if lo == hi else f"{lo:.3g} to {hi:.3g}"

                level = onp.all(gamma == 0)
                path = ("level" if level else f"climbing at {angles(gamma)} deg" if onp.all(gamma >= 0) else
                        f"descending at {angles(-gamma)} deg" if onp.all(gamma <= 0) else
                        f"at a flight path angle of {angles(gamma)} deg")  # fmt: skip
                if angle is None:  # No `Trim` kept its flight path
                    path += " (for a climb or a glide, review the op_point of its Trim)"
                elif not level:
                    path += " (from its Trim)"
                turning = f"turning at a bank of {angles(bank)} deg" if onp.any(onp.abs(bank) >= 0.05) else "straight"
                return modes, power["phugoid"], f"{turning} and {path}, with the air's added mass"
        # Numbers only: the modes of level flight from the stability derivatives, with those by rates and the speed
        aero = _arrays(analysis(airplane=about, op_point=op).run_with_stability_derivatives(u=True), n)
        modes = get_modes(about, op, mass, aero, g=g)
        return modes, None, ("as in straight, level flight (in a climb or a turn the spiral can differ, even in sign), "
                             "from its stability derivatives, since it gives no exact derivatives")  # fmt: skip

    def _modes(self) -> _Printed | None:
        if self.op_point is None or self.mass_props is None or self._first is None:
            return None
        states = self.states
        assert states is not None and states.op_point is not None and states.mass_props is not None
        n = states.n
        states.mass_props._check_that_it_has_inertia()
        modes, power, title = self._get_modes()
        section = _Printed(f"Modes by {self.names[0]}, {title}")
        if self._untrimmed is not None and self._untrimmed[0].any():
            untrimmed, keys, off, spread = self._untrimmed
            w = int(onp.nanargmax(onp.where(untrimmed, onp.abs(off), onp.nan)))
            where = "" if n == 1 else f" in {untrimmed.sum()} of {n} states, the most at {states.short[w]}"
            thrust = " with its Trim's thrust" if onp.any(self._thrust_moments()[:, w] != 0) else ""
            kept = self.op_point._of_trim()
            if not thrust and kept is not None and kept.thrust_moment is not None:  # Kept, but no longer of these states
                changed = "the op_point" if self.op_point._get_flight_path_angle_deg() is None else "the propulsors or the mass"
                thrust = f" without its Trim's thrust: {changed} changed since"
            turns = onp.any(self._rotation_moments()[:, w] != 0)
            need = thrust + ("," if thrust and turns else "") + (" beyond what its rotation needs" if turns else "")
            differ = f", more than the analyses differ ({spread[w]:.3f})" if len(self._first_names) > 1 else ""
            section.lines.append(f"  Not trimmed{where}: {keys[w]} {off[w]:.3f} about the CG{need}{differ}. Trim first "
                                 "(asb.Trim), then review trim.op_point.")  # fmt: skip

        def arr(x) -> onp.ndarray:
            return onp.broadcast_to(onp.ravel(onp.asarray(x, dtype=float)), (n,))

        def constants(wn: float, zeta: float) -> str:  # Of a pair that doesn't oscillate: its two real roots
            root = onp.sqrt(zeta**2 - 1)
            return f"{1 / (wn * (zeta + root)):.3g} and {1 / (wn * (zeta - root)):.3g} s"

        parts = []
        for name in ("short_period", "phugoid", "dutch_roll"):
            wn, zeta = arr(modes[name]["natural_frequency"]), arr(modes[name]["damping_ratio"])
            label = name.replace("_", " ")
            gone = ~onp.isfinite(wn) | (zeta <= -1)  # A real root > 0
            slow = onp.isfinite(wn) & (zeta >= 1)  # Two real roots < 0: no oscillation
            # A phugoid that grows with the thrust held, but not at constant power: the propulsion decides
            decides = (onp.zeros(n, dtype=bool) if name != "phugoid" or power is None else
                       (arr(modes[name]["eigenvalue_real"]) > 0) & (arr(power["eigenvalue_real"]) < 0))  # fmt: skip
            if n == 1:
                parts.append(f"{label} diverges (a real root > 0)" if gone[0] else
                             f"{label} doesn't oscillate (damping {zeta[0]:.2f}): time constants {constants(wn[0], zeta[0])}"
                             if slow[0] else f"{label} {wn[0] / (2 * onp.pi):.3g} Hz, damping {zeta[0]:.2f}")  # fmt: skip
                if decides[0]:
                    assert power is not None
                    parts[-1] += (f" with the thrust held, dies out at constant power (damping "
                                  f"{arr(power['damping_ratio'])[0]:.2f}): it depends on the propulsion")  # fmt: skip
                continue
            if gone.all():
                parts.append(f"{label} diverges in all states")
                continue
            w = int(onp.nanargmin(onp.where(gone, onp.nan, zeta)))
            text = f"{label}: least damping {zeta[w]:.2f} (at {states.short[w]}), up to {onp.nanmax(zeta[~gone]):.2f}"
            swings = ~gone & ~slow
            if swings.any():
                hz = wn[swings] / (2 * onp.pi)
                text += f"; {hz.min():.3g} to {hz.max():.3g} Hz"
            if slow.any():
                root = onp.sqrt(zeta[slow] ** 2 - 1)
                taus = f"time constants {onp.min(1 / (wn[slow] * (zeta[slow] + root))):.3g} to {onp.max(1 / (wn[slow] * (zeta[slow] - root))):.3g} s"
                text += f"; doesn't oscillate in {slow.sum()} states: {taus}" if swings.any() else f"; doesn't oscillate: {taus}"
            text += f"; diverges in {gone.sum()} states" if gone.any() else ""
            if decides.any():
                text += (f"; grows with the thrust held but dies out at constant power in {decides.sum()} states: it "
                         "depends on the propulsion")  # fmt: skip
            parts.append(text)
        section.lines += ["  " + "; ".join(parts)] if n == 1 else [f"  {p}" for p in parts]
        tau = -1 / arr(modes["roll_subsidence"]["eigenvalue_real"])
        spiral = arr(modes["spiral"]["eigenvalue_real"])
        w = int(onp.nanargmax(spiral))  # The least stable
        roll = (f"roll time constant {tau[0]:.3g} s" if n == 1 else f"roll time constant {onp.nanmin(tau):.3g} to "
                f"{onp.nanmax(tau):.3g} s (the slowest at {states.short[int(onp.nanargmax(tau))]})")  # fmt: skip
        spiral_text = ("spiral doubles" if spiral[w] > 0 else "spiral halves") + f" in {onp.log(2) / abs(spiral[w]):.3g} s"
        spiral_text += "" if n == 1 else f" (at {states.short[w]}, the slowest to return)"
        section.lines.append(f"  {roll}; {spiral_text}")
        self.data["modes"] = {mode: {key: self._shaped(onp.array(arr(value))) for key, value in numbers.items()}
                              for mode, numbers in modes.items()}  # fmt: skip
        return section


def _decide_differently(local: Any, secant: Any) -> Any:
    """
    Where the local static margin and the one over +-2 degrees decide differently, the rule of `asb.review()`,
    `mfg.ThreeView` and the review page: they differ by more than `_LEAST_MARGIN` (5 points of c_ref), or by more than
    `_MARGINS_ALIKE` (1 point) and fall on different sides of 0 or of `_LEAST_MARGIN`; not where either is NaN.
    """
    local, secant = onp.asarray(local, dtype=float), onp.asarray(secant, dtype=float)
    with onp.errstate(invalid="ignore"):
        gap = onp.abs(secant - local)
        across = ((local < 0) != (secant < 0)) | ((local < _LEAST_MARGIN) != (secant < _LEAST_MARGIN))
        differ = (gap > _LEAST_MARGIN) | (across & (gap > _MARGINS_ALIKE))
    return differ & onp.isfinite(local) & onp.isfinite(secant)


def _arrays(results: dict, n: int) -> dict[str, onp.ndarray]:
    """An analysis's results that are numbers, each of the n states: (n,), or (n, 3) for a vector, such as "F_g"."""
    out = {}
    for key, value in results.items():
        if isinstance(value, list) and len(value) == 3 and all(isinstance(v, (float, int, onp.ndarray, onp.generic)) for v in value):
            value = onp.stack([onp.broadcast_to(onp.asarray(v, dtype=float), (n,)) for v in value], axis=-1)
        if not isinstance(value, (float, int, onp.ndarray, onp.generic)) or onp.asarray(value).dtype.kind not in "fi":
            continue
        value = onp.asarray(value, dtype=float)
        if value.size in (1, n):
            out[key] = onp.broadcast_to(onp.ravel(value), (n,)).copy()
        elif value.shape in ((n, 3), (3,)):
            out[key] = onp.broadcast_to(value, (n, 3)).copy()
    return out


def _failed(title: str, error: Exception, what: str | None = None, meaning: str | None = None) -> _Printed:
    """
    A part of the review that failed: it says what the reader misses, keeps the error, and warns, so that
    `warnings.simplefilter("error")` raises it (where the error is handled, so that its traceback follows it), as the
    tests do.
    """
    from aerosandbox._callers import _user_stacklevel

    text = f"{what or f'The design review part {title!r}'} failed, so {meaning or _MEANING[title]}: {type(error).__name__}: {error}"
    warnings.warn(text, RuntimeWarning, stacklevel=_user_stacklevel())
    return _Printed(title, [f"{title}: not shown. {text[:160]}"], failed=True)


def _names(parts: list, kind: str) -> list[str]:
    """
    The parts' names, or where each is in its airplane's list of its kind, as the analyses' warnings name them, such as
    "wings[2]"; a name that two share, with that place, such as "Wing (wings[1])".
    """
    names = [part.name or f"{kind}[{k}]" for k, part in enumerate(parts)]
    return [f"{name} ({kind}[{k}])" if names.count(name) > 1 else name for k, name in enumerate(names)]
