"""
A review of a finished design, as a critical colleague would give it: its sizes, at its own scale, what is worth a look,
what drives the optimum, the same numbers by other analyses, and its modes. It prints as text, at most about 40 lines,
and its findings are data (`DesignReview.findings`).

It gives facts with amounts and points at what is worth a look; it never says that a design is wrong. Warnings for what
is surely wrong (an airfoil whose sides cross) are the analyses' own (`np._dispatch.check_at_solution()`).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Sequence

import numpy as onp

if TYPE_CHECKING:
    from aerosandbox.geometry.airplane import Airplane
    from aerosandbox.geometry.wing import Wing
    from aerosandbox.optimization.opti import OptiSol
    from aerosandbox.performance import OperatingPoint
    from aerosandbox.weights.mass_properties import MassProperties

_Kind = Literal[
    "sides cross", "neck", "thinner than stock", "chord grows outboard", "chord pinched", "hinge bends",
    "sharp nose", "wavy side", "outside the skin", "tight constraint", "missed requirement", "wrong model",
    "analyses disagree",
]  # fmt: skip
# Kinds that are surely wrong, or make the numbers doubtful, come first; the others by their amount relative to the part's own size
_FIRST: tuple[_Kind, ...] = ("sides cross", "neck", "wrong model", "missed requirement", "analyses disagree", "outside the skin",
                             "thinner than stock")

# A change smaller than this part of a wing's largest chord is too small to show in its table (four digits), so it is
# not a finding either: an optimizer holds an inequality to its feasibility tolerance, not exactly.
_RESOLUTION = 1e-3

# The nose radius of the NACA 4-digit airfoils, r / c = 1.1019 (t / c) ** 2 (Abbott and von Doenhoff, "Theory of Wing
# Sections", 1959, eq. 6.3), and the depth of a side's waves (`_deepest_wave()`), over the airfoils of AeroSandbox's
# database (mostly UIUC's), each fitted as a Kulfan airfoil (measured 2027-01-01): a section is worth a look where it is
# beyond all but a thousandth of them, as the sharpest two of 2,174 are. A rank among real airfoils, not a chosen limit.
_DATABASE = "2,174"
_NACA_NOSE = 1.1019
_SHARP = 0.175  # Of NACA's nose radius for the same thickness: the 0.1% quantile
_SHARP_SHARE = "99.9%"
_WAVE = {"upper": 0.0024, "lower": 0.0075}  # Amplitude over the chord, of each side: the 0.1% quantiles
_WAVE_SHARE = "99.9%"


@dataclass(frozen=True)
class Finding:
    """
    One thing worth a look, with its place and amount.

    Experimental: its names, arguments and results may change in any 5.x release.

    Attributes
    ----------
    kind : str
        What it is, such as "chord grows outboard" (see `DesignReview`).
    part : str
        The part's name, such as a wing's, or "optimum".
    place : str
        Where, such as "section 3 (y = 500 mm)" or the line of code of a constraint.
    amount : float
        How much, in `unit`.
    unit : str
        Such as "mm", "deg", "%" or "% of the objective".
    text : str
        The line that the review prints.
    size : float
        The amount relative to the part's own size, which ranks findings of kinds that are not surely wrong.
    """

    kind: _Kind
    part: str
    place: str
    amount: float
    unit: str
    text: str
    size: float = 0.0

    def __str__(self) -> str:
        return self.text


@dataclass
class Section:
    """
    One section of a review: a title, its lines of text, its findings, and its numbers by name.

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    title: str
    lines: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)


def _f(x) -> float:
    """A number, from a number or an array of one."""
    return float(onp.ravel(onp.asarray(x, dtype=float))[0])


def _mm(x) -> str:
    """A length [m] in mm, to a tenth of a mm below a meter, then to a mm."""
    x = 1e3 * _f(x)
    return f"{x:.1f}" if abs(x) < 1e3 else f"{x:.0f}"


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


def _kulfan(airfoil, cache: dict):
    """The airfoil as a `KulfanAirfoil`, fitted once per airfoil, or None if it can't be."""
    from aerosandbox.geometry.airfoil.kulfan_airfoil import KulfanAirfoil

    if isinstance(airfoil, KulfanAirfoil):
        return airfoil
    key = id(airfoil)
    if key not in cache:
        try:
            cache[key] = airfoil.to_kulfan_airfoil()
        except Exception:
            cache[key] = None
    return cache[key]


_X_ALL = onp.linspace(0.0025, 0.9975, 400)
_X_INNER = onp.linspace(0.05, 0.95, 181)  # "Thinnest" is between 5% and 95% of the chord: the edges are thin by design


def _section_sizes(airfoil, chord: float, cache: dict) -> dict[str, Any]:
    """A section's sizes [m], and the airfoil's shape numbers."""
    kulfan = _kulfan(airfoil, cache)
    shape = kulfan if kulfan is not None else airfoil
    t_all = onp.asarray(shape.local_thickness(_X_ALL), dtype=float)
    t_inner = onp.asarray(shape.local_thickness(_X_INNER), dtype=float)
    i, j = int(onp.argmax(t_all)), int(onp.argmin(t_inner))
    out = {
        "thickest": chord * t_all[i], "thickest_x": _X_ALL[i],
        "thinnest": chord * t_inner[j], "thinnest_x": _X_INNER[j],
        "t_over_c": t_all[i], "nose": onp.nan, "nose_ratio": onp.nan, "TE": onp.nan, "waves": {},
    }  # fmt: skip
    try:
        out["TE"] = chord * _f(shape.TE_thickness)
    except Exception:
        pass
    if kulfan is not None:
        r = _f(kulfan.LE_radius())
        out["nose"] = chord * r
        out["nose_ratio"] = r / (_NACA_NOSE * t_all[i] ** 2) if t_all[i] > 0 else onp.nan
        for side in ("upper", "lower"):
            out["waves"][side] = _deepest_wave(kulfan, side)
    return out


_X_SIDE = (1 - onp.cos(onp.linspace(0, onp.pi, 301))) / 2


def _deepest_wave(kulfan, side: Literal["upper", "lower"]) -> tuple[float, float, float]:
    """
    The largest wave of a side of an airfoil: (amplitude, start, end), as fractions of the chord; zeros if there is none.

    A wave is a hollow (which a film stretched over the side would bridge) with a crest behind it: the side bulges out
    again before the trailing edge. Its amplitude is the smaller of the two: the hollow's depth under the film, and the
    crest's height over the straight line from the hollow's end to the trailing edge. So a hollow that runs out at the
    trailing edge, the side's own kind (the reflex of an upper side, the aft camber of a lower one), has none.
    """
    xy = onp.asarray(getattr(kulfan, f"{side}_coordinates")(_X_SIDE), dtype=float)
    x, y = xy[:, 0], xy[:, 1] if side == "upper" else -xy[:, 1]
    hull = _upper_hull(x, y)  # The film's points of contact
    best = (0.0, 0.0, 0.0)
    for a, b in zip(hull[:-1], hull[1:]):
        if b - a < 2 or b == len(x) - 1:
            continue
        film = y[a] + (y[b] - y[a]) * (x[a + 1 : b] - x[a]) / (x[b] - x[a])
        depth = _f(onp.max(film - y[a + 1 : b]))
        chord_behind = y[b] + (y[-1] - y[b]) * (x[b:] - x[b]) / (x[-1] - x[b])
        crest = _f(onp.max(y[b:] - chord_behind))
        amplitude = min(depth, crest)
        if amplitude > best[0]:
            best = (amplitude, _f(x[a]), _f(x[b]))
    return best


class DesignReview:
    """
    A review of a design: its sizes at its own scale, what is worth a look, what drives the optimum, the same numbers by
    independent analyses, and its modes. `print(review)` shows it in at most about 40 lines; `review.findings` are its
    findings as data, the surely wrong first, then by their size relative to the part's own.

    It needs only an airplane of numbers; each further input adds a section: `op_point` the second opinion (lift, drag,
    static margin, Cn_beta and Cl_beta by `AeroBuildup`, `VortexLatticeMethod` and `LiftingLine`); with `mass_props`
    too, about the center of gravity, and the modes; `sol` what drives the optimum (bounds hit, tight constraints ranked
    by their sensitivity, missed requirements, models outside their domains).

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    airplane : Airplane
        The design, with numbers (after a solve, `sol(airplane)`, or give `sol` and it applies it).
    op_point : OperatingPoint | None
        A flight condition to analyze it at, such as the design point; one point.
    mass_props : MassProperties | None
        Its mass properties: moments about its center of gravity, and the modes.
    sol : OptiSol | None
        The solution of the optimization that made it.
    min_thickness : float | None
        The least thickness that the build can make [m], such as a foam core's or a printed wall's: sections thinner
        than it are findings. None: no such finding, since only the builder knows it.
    analyses : Sequence[str]
        The analyses of the second opinion, by name.

    Examples
    --------
    >>> review = asb.DesignReview(airplane, op_point=asb.OperatingPoint(velocity=10, alpha_deg=3))
    >>> print(review)
    >>> [f.kind for f in review.findings]
    """

    def __init__(
        self,
        airplane: "Airplane",
        *,
        op_point: "OperatingPoint | None" = None,
        mass_props: "MassProperties | None" = None,
        sol: "OptiSol | None" = None,
        min_thickness: float | None = None,
        analyses: Sequence[Literal["AeroBuildup", "VortexLatticeMethod", "LiftingLine", "NonlinearLiftingLine"]] = (
            "AeroBuildup", "VortexLatticeMethod", "LiftingLine"),
    ):  # fmt: skip
        if sol is not None:
            airplane = sol(airplane)
            op_point = None if op_point is None else sol(op_point)
            mass_props = None if mass_props is None else sol(mass_props)
        self.airplane = airplane
        self.op_point = op_point
        self.mass_props = mass_props
        self.sol = sol
        self.min_thickness = min_thickness
        self.analyses = tuple(analyses)
        self.sections: list[Section] = []
        self.seconds: dict[str, float] = {}
        self._kulfans: dict = {}
        self._aero: dict | None = None
        # The findings first, whose places the table of sizes shows; it prints first
        for title, make in (("Worth a look", self._geometry_findings), ("Sizes", self._sizes),
                            ("The optimum", self._optimum), ("Second opinion", self._second_opinion),
                            ("Modes", self._modes)):  # fmt: skip
            start = time.perf_counter()
            try:
                section = make()
            except Exception as error:  # A review that fails says where, and goes on with the rest
                section = Section(title, [f"  (failed: {type(error).__name__}: {str(error)[:120]})"])
            self.seconds[title] = time.perf_counter() - start
            if section is not None:
                self.sections.append(section)
        self.sections.sort(key=lambda s: not s.title.startswith("Sizes"))

    ### Its results
    @property
    def findings(self) -> list[Finding]:
        """All findings of all sections, the surely wrong first, then by their size relative to the part's own."""
        found = [f for s in self.sections for f in s.findings]
        return sorted(found, key=lambda f: (f.kind not in _FIRST, _FIRST.index(f.kind) if f.kind in _FIRST else 0, -f.size))

    def add(self, title: str, lines: Sequence[str] = (), findings: Sequence[Finding] = (), **data) -> "DesignReview":
        """Add a section of one's own, such as a requirement of the design's own kind; returns the review."""
        self.sections.append(Section(title, list(lines), list(findings), data))
        return self

    def to_text(self, max_findings: int | None = 6) -> str:
        """The review as text; `max_findings=None` lists all findings, not only the first ones."""
        a = self.airplane
        wings = list(a.wings)
        head = f"Design review of {a.name}"
        if wings:
            main = max(wings, key=lambda w: _f(w.area()))
            head += f": span {_mm(main.span())} mm"
        if self.mass_props is not None:
            head += f", {1e3 * _f(self.mass_props.mass):.4g} g, CG at x = {_mm(self.mass_props.x_cg)} mm"
        lines = [head]
        findings = self.findings
        for section in self.sections:
            if section.title == "Worth a look":
                listed = [f for f in findings if f.kind != "tight constraint"]  # Which "The optimum" lists
                shown = listed if max_findings is None else listed[:max_findings]
                title = "Worth a look" + (f" ({len(shown)} of {len(listed)}; all in review.findings)" if len(shown) < len(listed) else "")
                lines += [title, *(f"  {f.text}" for f in shown)] if listed else ["Worth a look: nothing found"]
            elif section.lines:
                lines += [section.title, *section.lines]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_text()

    def __repr__(self) -> str:
        return self.to_text()

    ### The sections
    def _measure(self) -> None:
        """The numbers of each wing's sections, for the sizes and the findings."""
        self._wings = list(self.airplane.wings)  # Placed copies: each call of `airplane.wings` makes new ones
        self._geometry: list[dict] = []
        for wing in self._wings:
            chords = onp.array([_f(x.chord) for x in wing.xsecs])
            quarter = onp.asarray(wing._compute_points(0.25), dtype=float)  # (n, 3)
            s = onp.concatenate([[0.0], onp.cumsum(onp.linalg.norm(onp.diff(quarter[:, 1:], axis=0), axis=1))])
            # Along the span from the root: for a wing that is not mirrored, such as a fin, the end nearer the
            # airplane's reference point, whichever way its sections run
            ref = onp.asarray(self.airplane.xyz_ref, dtype=float)[1:]
            if not wing.symmetric and onp.linalg.norm(quarter[-1, 1:] - ref) < onp.linalg.norm(quarter[0, 1:] - ref):
                s = s[-1] - s
            sizes = [_section_sizes(x.airfoil, c, self._kulfans) for x, c in zip(wing.xsecs, chords)]
            self._geometry.append({"chords": chords, "s": s, "sizes": sizes, "quarter": quarter, "flagged": set()})

    def _sizes(self) -> Section:
        section = Section("Sizes [mm, deg] (y along the span; thinnest between 5 and 95% of the chord)")
        areas = [_f(w.area()) for w in self._wings]
        main = self._wings[int(onp.argmax(areas))] if areas else None
        for wing, g in zip(self._wings, self._geometry):
            chords, s, sizes = g["chords"], g["s"], g["sizes"]
            n = len(chords)
            line = (f"  {wing.name}: span {_mm(wing.span())}, area {_f(wing.area()):.4g} m^2, AR {_f(wing.aspect_ratio()):.3g}, "
                    f"taper {_f(wing.taper_ratio()):.2f}, dihedral {_f(wing.mean_dihedral_angle_deg()):.1f}, "
                    f"MAC {_mm(wing.mean_aerodynamic_chord())}")  # fmt: skip
            if main is not None and wing is not main:
                lever = _f(wing.aerodynamic_center()[0] - main.aerodynamic_center()[0])
                S, c, b = _f(main.area()), _f(main.mean_aerodynamic_chord()), _f(main.span())
                v_h = _f(wing.area("xy")) * lever / (S * c)
                v_v = _f(wing.area("xz")) * lever / (S * b)
                volumes = [f"{v:.3g} {kind}" for v, kind in ((v_h, "horizontal"), (v_v, "vertical")) if abs(v) >= 0.001]
                line += f"; tail volume {', '.join(volumes)}" if volumes else ""
                section.data.setdefault("tail_volumes", {})[wing.name] = (v_h, v_v)
            section.lines.append(line)
            rows = [("y", "chord", "thickest", "at x/c", "thinnest", "nose r", "TE", "twist")]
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
                if max(off[0], off[1], point) > tolerance or off[2] > 0.005:  # The twist as the table shows it
                    show.append(i)
            show, between = sorted(set(show)), "; the others on straight lines between"
            if len(show) > 8:
                show, between = sorted({0, n - 1, *onp.linspace(0, n - 1, 7).round().astype(int), *g["flagged"]}), ""
            for i in sorted(show, key=lambda i: s[i]):
                z = sizes[i]
                rows.append((_mm(s[i]), _mm(chords[i]), _mm(z["thickest"]), f"{z['thickest_x']:.2f}", _mm(z["thinnest"]),
                             "-" if onp.isnan(z["nose"]) else _mm(z["nose"]), "-" if onp.isnan(z["TE"]) else _mm(z["TE"]),
                             f"{_f(wing.xsecs[i].twist_deg):.2f}"))  # fmt: skip
            widths = [max(len(r[k]) for r in rows) for k in range(len(rows[0]))]
            section.lines += ["    " + "  ".join(v.rjust(w) for v, w in zip(r, widths)) for r in rows]
            if len(show) < n:
                section.lines[-1] += f"   ({len(show)} of {n} sections{between})"
        for fuselage in self.airplane.fuselages:
            widest = max((max(_f(x.width), _f(x.height)) for x in fuselage.xsecs), default=0.0)
            section.lines.append(f"  {fuselage.name}: length {_mm(fuselage.length())}, widest {_mm(widest)}")
        return section

    def _geometry_findings(self) -> Section:
        self._measure()
        section = Section("Worth a look")
        for wing, g in zip(self._wings, self._geometry):
            chords, s, sizes = g["chords"], g["s"], g["sizes"]
            n = len(chords)
            tolerance = _RESOLUTION * max(_f(chords.max()), 1e-12)
            name = wing.name
            raw: list[tuple[int, Finding]] = []  # (section, finding) at each place: one per kind is kept below

            def at(i: int) -> str:
                return f"y = {_mm(s[i])} mm (section {i})"

            def add(i: int, kind: _Kind, amount: float, unit: str, text: str, size: float) -> None:
                raw.append((i, Finding(kind, name, at(i), amount, unit, f"{name}: {text}", size)))

            for i, z in enumerate(sizes):
                c = chords[i]
                if z["thinnest"] < 0:
                    add(i, "sides cross", -1e3 * z["thinnest"], "mm", f"the airfoil's sides cross, {_mm(-z['thinnest'])} mm "
                        f"deep at {z['thinnest_x']:.0%} of the chord at {at(i)}: no inside there", -z["thinnest"] / c)  # fmt: skip
                if self.min_thickness is not None and z["thinnest"] < self.min_thickness:
                    add(i, "thinner than stock", 1e3 * z["thinnest"], "mm", f"{_mm(z['thinnest'])} mm thick at "
                        f"{z['thinnest_x']:.0%} of the chord at {at(i)}, under the {_mm(self.min_thickness)} mm that the "
                        f"build makes", 1 - z["thinnest"] / self.min_thickness)  # fmt: skip
                if z["nose_ratio"] < _SHARP:
                    add(i, "sharp nose", 1e3 * z["nose"], "mm", f"nose radius {_mm(z['nose'])} mm at {at(i)}, "
                        f"{z['nose_ratio']:.0%} of a NACA airfoil's of its thickness: sharper than {_SHARP_SHARE} of the "
                        f"{_DATABASE} airfoils of the database", (1 - z["nose_ratio"]) * _NACA_NOSE * z["t_over_c"] ** 2)  # fmt: skip
                for side, (depth, start, end) in z["waves"].items():
                    if depth > _WAVE[side]:
                        add(i, "wavy side", 1e3 * c * depth, "mm", f"a wave in the {side} side {_mm(c * depth)} mm deep "
                            f"between {start:.0%} and {end:.0%} of the chord at {at(i)}: deeper than in {_WAVE_SHARE} of "
                            f"the {_DATABASE} airfoils of the database", depth)  # fmt: skip
            # The chords along the span, and where the wing joins its mirror image
            joined = bool(wing.symmetric) and abs(_f(g["quarter"][0, 1])) < tolerance
            for i in range(n - 1):
                inner, outer = (i, i + 1) if s[i + 1] > s[i] else (i + 1, i)
                if chords[outer] - chords[inner] > tolerance:
                    add(outer, "chord grows outboard", 1e3 * (chords[outer] - chords[inner]), "mm",
                        f"the chord grows outboard from {_mm(chords[inner])} to {_mm(chords[outer])} mm between y = "
                        f"{_mm(s[inner])} and {_mm(s[outer])} mm", (chords[outer] - chords[inner]) / chords[outer])  # fmt: skip
            for i in range(n):
                neighbors = [j for j in (i - 1, i + 1) if 0 <= j < n]
                if not (len(neighbors) == 2 or (i == 0 and joined and n > 1)):
                    continue
                beside = max(sizes[j]["thickest"] for j in neighbors)
                if chords[i] < beside:  # Shorter than the wing beside it is thick: a neck, not a wing
                    add(i, "neck", 1e3 * chords[i], "mm", f"the chord is {_mm(chords[i])} mm at {at(i)}, less than the "
                        f"wing beside it is thick ({_mm(beside)} mm): a neck", 1 - chords[i] / beside)  # fmt: skip
            # Where the chord along the span is convex: below the least concave curve over it, by the same hull as a side's
            # waves. How far it lies below doesn't depend on how many sections the wing has.
            order = onp.argsort(s, kind="stable")
            xs, cs = s[order], chords[order]
            hull = _upper_hull(xs, cs)
            for a, b in zip(hull[:-1], hull[1:]):
                if b - a < 2:
                    continue
                line = cs[a] + (cs[b] - cs[a]) * (xs[a + 1 : b] - xs[a]) / (xs[b] - xs[a])
                k = int(order[a + 1 + int(onp.argmax(line - cs[a + 1 : b]))])
                dip = _f(onp.max(line - cs[a + 1 : b]))
                if dip > tolerance and not any(f.kind == "neck" and j == k for j, f in raw):
                    add(k, "chord pinched", 1e3 * dip, "mm", f"the chord is convex along the span between y = {_mm(xs[a])} and "
                        f"{_mm(xs[b])} mm: at {at(k)}, {_mm(dip)} mm ({dip / max(chords[k], 1e-12):.0%}) short of the straight line",
                        dip / max(chords[k], 1e-12))  # fmt: skip
            # Hinge lines: a bend in the plane of the wing, not that of a break in dihedral
            surfaces: dict[str, list[int]] = {}
            for i, xsec in enumerate(wing.xsecs[:-1]):
                for cs in xsec.control_surfaces:
                    surfaces.setdefault(cs.name, []).append(i)
            for cs_name, panels in surfaces.items():
                fractions = onp.zeros(n)
                for i in panels:
                    cs = next(c for c in wing.xsecs[i].control_surfaces if c.name == cs_name)
                    fractions[i] = fractions[i + 1] = _f(cs.hinge_point)
                points = onp.asarray(wing._compute_points(fractions), dtype=float)
                for i in range(1, n - 1):
                    if not (i - 1 in panels and i in panels):
                        continue
                    a, b = points[i] - points[i - 1], points[i + 1] - points[i]
                    sweep = [onp.degrees(onp.arctan2(v[0], onp.hypot(v[1], v[2]))) for v in (a, b)]
                    bend = abs(sweep[1] - sweep[0])
                    if onp.radians(bend) * min(onp.linalg.norm(a), onp.linalg.norm(b)) > tolerance:
                        add(i, "hinge bends", bend, "deg", f"the hinge line of {cs_name} bends {bend:.1f} deg in the "
                            f"wing's plane at {at(i)}: two pieces there, or a straight hinge", onp.radians(bend))  # fmt: skip
            # One finding per kind: the worst place, and how many others
            for kind in dict.fromkeys(f.kind for _, f in raw):
                places = [(i, f) for i, f in raw if f.kind == kind]
                i, worst = max(places, key=lambda p: p[1].size)
                g["flagged"].add(i)
                if len(places) > 1:
                    others = "all sections" if len(places) == n else f"{len(places)} places"
                    worst = replace(worst, text=f"{worst.text} (worst of {others})")
                section.findings.append(worst)
        # Volumes are spaces that the air never sees: one outside the skin is in the air, and no analysis counts its drag
        for volume in self.airplane.volumes:
            try:
                points, _ = volume.mesh()
                out_by = _f(onp.max(onp.asarray(self.airplane.signed_distance(onp.asarray(points)), dtype=float)))
            except Exception:
                continue
            size = _f(onp.ptp(onp.asarray(points), axis=0).max())
            if out_by > _RESOLUTION * size:
                section.findings.append(Finding("outside the skin", volume.name, "", 1e3 * out_by, "mm",
                    f"{volume.name}: sticks out of the skin by {_mm(out_by)} mm, into the air, where no analysis counts its drag",
                    out_by / size))  # fmt: skip
        return section

    def _optimum(self) -> Section | None:
        sol = self.sol
        if sol is None:
            return None
        section = Section("The optimum")
        out = section.findings
        validity = sol.validity_report()
        for text in validity.get("wrong", []):
            out.append(Finding("wrong model", "optimum", "", 1.0, "", str(text), 1.0))
        requirements = sol.requirements()
        for row in requirements:
            if row["kind"] == "requirement" and not row["met"]:
                out.append(Finding("missed requirement", "optimum", str(row["location"]), _f(row["margin"]), "",
                    f"requirement {row['name']} missed by {-_f(row['margin']):.3g} at {row['worst_point']}", 1.0))  # fmt: skip
        # The inequalities that bind and the bounds that are hit (equalities define the problem: easing one means
        # nothing), ranked by their sensitivity: the percent of the objective that easing the limit by 1% gains, as
        # `sensitivity_report()` gives it. Where `requirements()` has the columns of `subject_to(why=, source=)`
        # (branch v5-reasons), each line also says why the limit is there, and its sensitivity per step in the
        # objective's own units.
        report = sol.sensitivity_report()
        worth = {(c["constraint"], c["location"]): c["normalized"] for c in report["constraints"]}
        binding = [row for row in requirements if row["kind"] in ("constraint", "bound")]
        ranked = []
        for row in binding:
            normalized = worth.get((row["name"], row["location"]), onp.nan)
            ranked.append((abs(normalized) if onp.isfinite(normalized) else -1.0, row))
        ranked.sort(key=lambda p: -p[0])
        for value, row in ranked[:5]:
            what = "hit" if row["kind"] == "bound" else "binds"
            per_step = row.get("sensitivity", row.get("price"))  # The name on v5-reasons, once renamed, or before
            if per_step is not None and onp.all(onp.isfinite(per_step)) and row.get("step") is not None:
                gain = _f(onp.sum(onp.abs(per_step)))
                share = f" ({gain / abs(report['objective']):.2%} of it)" if report["objective"] else ""
                sensitivity = f"sensitivity {gain:.3g} of the objective{share} per {_f(row['step']):.3g} of the limit"
            elif value >= 0:
                sensitivity = f"sensitivity {value:.2g}% of the objective per 1% of the limit"
            else:
                sensitivity = f"at a limit of zero: sensitivity {_f(onp.abs(row['multiplier'])):.3g} of the objective per unit"
            reason = ", ".join(str(x) for x in (row.get("source"), row.get("why")) if x)
            section.lines.append(f"  {row['name']} {what}: {sensitivity}" + (f"; {reason}" if reason else "") + f" ({row['location']})")
            section.findings.append(Finding("tight constraint", "optimum", str(row["location"]), max(value, 0.0),
                                            "% of the objective per %", f"{row['name']} {what}", 0.0))  # fmt: skip
        if len(ranked) > 5:
            section.lines.append(f"  and {len(ranked) - 5} more that bind: sol.requirements()")
        if not binding:
            section.lines.append("  no inequality binds and no bound is hit")
        worst = sorted(validity.get("neuralfoil", []), key=lambda d: d["confidence"])[:1]
        for d in worst:
            section.lines.append(f"  least NeuralFoil confidence {_f(d['confidence']):.2f} ({d['location']})")
        domains = [d for d in validity.get("domains", []) if d["distance"] > 0][:2]
        for d in domains:
            section.lines.append(f"  {d['model']}: {d['input']} = {_f(d['value']):.4g}, outside its {d['lower']:.4g} to {d['upper']:.4g}")
        section.data["sensitivity_report"] = report
        return section

    def _op_text(self) -> str:
        op = self.op_point
        assert op is not None
        return f"{_f(op.velocity):.3g} m/s, alpha {_f(op.alpha_deg):.2f} deg"

    def _cg_airplane(self) -> "Airplane":
        airplane = self.airplane
        if self.mass_props is not None:
            airplane = copy.copy(airplane)
            airplane.xyz_ref = onp.asarray(self.mass_props.xyz_cg, dtype=float)
        return airplane

    def _second_opinion(self) -> Section | None:
        if self.op_point is None:
            return None
        import aerosandbox as asb

        airplane = self._cg_airplane()
        about = "the CG" if self.mass_props is not None else f"x = {_mm(airplane.xyz_ref[0])} mm"
        section = Section(f"Second opinion at {self._op_text()}, about {about}")
        rows: dict[str, dict[str, float]] = {}
        confidence = None
        for name in self.analyses:
            start = time.perf_counter()
            try:
                analysis = getattr(asb, name)(airplane, self.op_point)
                r = analysis.run_with_stability_derivatives(p=name == "AeroBuildup", q=name == "AeroBuildup", r=name == "AeroBuildup")
            except Exception as error:
                section.lines.append(f"  {name} failed: {type(error).__name__}: {str(error)[:100]}")
                continue
            self.seconds[name] = time.perf_counter() - start
            c_ref = _f(airplane.c_ref)
            rows[name] = {
                "CL": _f(r["CL"]),
                "CD": _f(r["CD"]) if name != "VortexLatticeMethod" else onp.nan,  # Induced only
                "static margin": (_f(r["x_np"]) - _f(airplane.xyz_ref[0])) / c_ref,
                "Cn_beta": _f(r["Cnb"]),
                "Cl_beta": _f(r["Clb"]),
            }
            if name == "AeroBuildup":
                self._aero = r
                strips = getattr(r, "strip_analysis_confidences", None)
                if strips is None:
                    strips = r.get("analysis_confidence", onp.nan)
                confidence = _f(onp.min(onp.asarray(strips, dtype=float)))
        names = list(rows)
        short = {"AeroBuildup": "AeroBuildup", "VortexLatticeMethod": "lattice", "LiftingLine": "lifting line",
                 "NonlinearLiftingLine": "nonlinear LL"}  # fmt: skip
        table: list[tuple[str, ...]] = [("", *(short.get(n, n) for n in names), "spread")]
        for key, form in (("CL", "{:.3f}"), ("CD", "{:.4f}"), ("static margin", "{:.1%}"), ("Cn_beta", "{:.4f}"), ("Cl_beta", "{:.4f}")):
            values = onp.array([rows[n][key] for n in names])
            finite = values[onp.isfinite(values)]
            largest = onp.max(onp.abs(finite)) if len(finite) else 0.0
            spread = (finite.max() - finite.min()) / largest if len(finite) > 1 and largest > 0 else onp.nan
            if key == "static margin" and len(finite) > 1:
                spread_text = f"{100 * (finite.max() - finite.min()):.1f} pt"  # Of c_ref: a margin's spread in its own unit
            else:
                spread_text = "-" if onp.isnan(spread) else f"{spread:.0%}"
            shown = onp.array([_f(form.format(v).rstrip("%")) / (100 if "%" in form else 1) for v in finite])
            if key in ("static margin", "Cn_beta", "Cl_beta") and len(shown) > 1 and shown.min() < 0 < shown.max():
                # Whether it is stable is their sign, as shown: where the analyses disagree on it, none can be trusted
                said = ", ".join(f"{short.get(n, n)} {form.format(v)}" for n, v in zip(names, values) if onp.isfinite(v))
                section.findings.append(Finding("analyses disagree", "airplane", self._op_text(), spread, "",
                    f"{key}: the analyses disagree on its sign, so on whether it is stable ({said})", spread))  # fmt: skip
            table.append((f"  {key}", *("-" if onp.isnan(v) else form.format(v) for v in values), spread_text))
            section.data[key] = dict(zip(names, values))
        widths = [max(len(r[k]) for r in table) for k in range(len(table[0]))]
        section.lines += ["  ".join(v.ljust(w) if k == 0 else v.rjust(w) for k, (v, w) in enumerate(zip(r, widths))) for r in table]
        if "VortexLatticeMethod" in names:
            section.lines.append("  (the lattice's CD is induced only, so it is left out)")
        if confidence is not None and onp.isfinite(confidence):
            section.lines.append(f"  least NeuralFoil confidence along the span (AeroBuildup): {confidence:.2f}")
        return section

    def _modes(self) -> Section | None:
        if self.op_point is None or self.mass_props is None or self._aero is None:
            return None
        from aerosandbox.dynamics.flight_dynamics.airplane import get_modes

        modes = get_modes(self._cg_airplane(), self.op_point, self.mass_props, self._aero)
        section = Section(f"Modes at {self._op_text()} (not trimmed: at this point as given)")
        parts = []
        for name in ("short_period", "phugoid", "dutch_roll"):
            m = modes[name]
            wn, zeta = _f(m["natural_frequency"]), _f(m["damping_ratio"])
            label = name.replace("_", " ")
            parts.append(f"{label} {wn / (2 * onp.pi):.3g} Hz, damping {zeta:.2f}" if onp.isfinite(wn) else f"{label} diverges (a real root > 0)")
        section.lines.append("  " + "; ".join(parts))
        roll = _f(modes["roll_subsidence"]["eigenvalue_real"])
        spiral = _f(modes["spiral"]["eigenvalue_real"])
        spiral_text = (f"spiral doubles in {onp.log(2) / spiral:.3g} s" if spiral > 0 else f"spiral halves in {onp.log(2) / -spiral:.3g} s")
        section.lines.append(f"  roll time constant {-1 / roll:.3g} s; {spiral_text}")
        section.data["modes"] = modes
        return section
