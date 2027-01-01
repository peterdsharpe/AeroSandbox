from collections.abc import Callable
from itertools import pairwise
from types import SimpleNamespace

import numpy as onp
import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.wing_wake import (
    interpolation_matrix,
    tall,
    wide,
)
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.trefftz_wake import (
    N_PER_SIDE,
    AirplaneWake,
    _WingPanels,
    _flat_step,
    _hat_weights,
    _node_widths,
    _has_values,
    _hinge,
    _is_zero_here,
    _smooth_step,
    _soft_abs,
    _states,
    _touching,
)
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import (
    _AirfoilStack,
    _get_airfoil_between,
    _has_own_aerodynamics,
)
from aerosandbox.common import _are_known_to_be_equal
from aerosandbox.geometry import Airfoil, ControlSurface, Wing
from aerosandbox.geometry._common import nonzero, square_root, stack_attribute
from aerosandbox.numpy._dispatch import _get_cases, hold
from aerosandbox.numpy.typing import Array, Scalar
from aerosandbox.library.aerodynamics.inviscid import (
    _inviscid_span_efficiency,
    _relative_aspect_ratios_of_a_vee,
)


class WingStrips:
    """
    All that AeroBuildup needs to know about the geometry of the wings of an airplane, as arrays over their strips.

    Each wing section has two strips, at the points of Gauss-Legendre quadrature over its span. So, their sums are exact
    for cubic functions, such as the roll damping of a tapered section: chord * y * y. Each strip has the airfoil of the
    straight surface between the cross-sections there (see `Wing.subdivide_sections()`).

    The order of the strips is by wing, then by section and strip from root to tip, and then by side: if the wing is
    symmetric, the right side of each strip comes before its left side.

    A wing that is given from tip to tip (with `symmetric=False`) also has two halves that influence each other. These
    meet in the middle of its span, measured along the wing, and can differ. So, the values on the other side of a strip
    are interpolated between those of the strips there. If the wing is made of optimization variables, it may be unknown
    whether it has two halves. Then, it is analyzed both ways, and `np.where` selects the result.

    Nothing here depends on the operating point. In an optimization with a fixed geometry, all of this is a constant.
    """

    # Set by `AeroBuildup._get_wing_strips()`, from the fuselages: the gain of each strip's lift, the offset of the part
    # that a fin carries over from inside of a fuselage, the sidewash at fins, and the crossflow around fuselages
    lift_gain: Array
    carried_lift_offset: Array
    fin_sidewash: Array
    body_crossflow: Array
    # Of a pair partly the halves of one wing (`_pair_halves`): each state's weight and the strips in it
    states: list[tuple[Scalar, "WingStrips | None"]]

    def __init__(
        self,
        wings: list[Wing],
        end_plate_factors: list,
        ends_outside: list | None = None,
        pair_force: dict | None = None,
        section_model: Callable | None = None,
    ):
        """
        Compute the geometry of the strips.

        Parameters
        ----------
        wings : list[Wing]
            The wings.
        end_plate_factors : list
            For each wing, the factor by which fuselages raise its effective aspect ratio [-]. Only used for wings that
            are not symmetric.
        ends_outside : list, optional
            For each wing, how far its first and last cross-sections lie outside of the fuselages (`AirplaneWake`), or None.
        pair_force : dict, optional
            The weights of the ways that pairs of halves meet, in place of their own: one state of `pair_states`.
        section_model : Callable, optional
            The `section_model` of `AeroBuildup`, which gives the aerodynamics of the strips' airfoils.
        """
        wings = [_split_middle_section(wing) for wing in wings]
        wing_properties = [
            self._get_wing_properties(wing, end_plate_factor)
            for wing, end_plate_factor in zip(wings, end_plate_factors)
        ]
        strips = [
            self._get_strips_of_wing(wing, properties)
            for wing, properties in zip(wings, wing_properties)
        ]
        n_strips = [len(s["side"]) for s in strips]
        # The strips of each wing
        self.slices = [
            slice(start, end) for start, end in pairwise(np.cumsum([0, *n_strips]))
        ]

        def block_diagonal(blocks):
            n = range(len(blocks))
            return _join_blocks(
                [[blocks[i] if i == j else None for j in n] for i in n], self.slices
            )

        def join(key):
            """Join the properties of the strips of all wings. For vectors, this has a row for each strip."""
            return np.concatenate([s[key] for s in strips])

        ### Properties of each strip
        self.n_strips = sum(n_strips)
        self.side = join("side")  # 1 on the right side, -1 on the left side
        # The index of the strip on the other side
        self.mirror = np.arange(self.n_strips) + np.concatenate(
            [s["side"] * wing.symmetric for s, wing in zip(strips, wings)]
        )
        # The matrix that gives the values on the other side of each strip. None if `mirror` does that for all wings.
        self.other_side = None
        if any(p["has_two_halves"] is not False for p in wing_properties):
            self.other_side = block_diagonal(
                [
                    np.eye(self.n_strips)[self.mirror][i, i]
                    if p["has_two_halves"] is False
                    else _blend(
                        p["has_two_halves"],
                        _hat_weights(-s["position"], s["position"], clamp=True),
                        np.eye(i.stop - i.start),
                    )
                    for i, p, s in zip(self.slices, wing_properties, strips)
                ]
            )
        self.chord = join("chord")  # [m]
        self.span = join("span")  # [m]
        self.area = join("area")  # [m^2]
        self.aerodynamic_center = join("aerodynamic_center")  # [m]
        # The local frame, in geometry axes. It is left-handed on the left side.
        self.xg, self.yg, self.zg = join("xg"), join("yg"), join("zg")
        self.quarter_chord_direction = join("quarter_chord_direction")
        # The direction of the bound vortex, along the quarter-chord line, such that a positive circulation lifts along zg
        handedness = np.sign(
            np.sum(np.cross(self.xg, self.quarter_chord_direction) * self.zg, axis=1)
        )
        self.bound_vortex_direction = self.quarter_chord_direction * handedness[:, None]
        self.span_axis = self.yg * handedness[:, None]  # The same, normal to the chord
        self.cos_sweep = np.sum(self.bound_vortex_direction * self.span_axis, axis=1)
        self.bound_vortex_dot_chord = np.sum(self.bound_vortex_direction * self.xg, axis=1)
        self.pitch_axis = np.cross(self.zg, self.xg)  # Of a nose-up pitching moment
        # How fast the chord grows along the bound vortex [m/m]
        self.chord_slope = join("chord_slope") * handedness
        # The vortices that the wake's induced velocity acts on, per unit of span: the bound vortex and the change of the
        # trailing legs' length over the chord (`_wings_aerodynamics`, induced drag)
        self.induced_force_axis = (
            self.bound_vortex_direction + (0.75 * self.chord_slope)[:, None] * self.xg
        ) / self.cos_sweep[:, None]
        self.tan_sweep = join("tan_sweep")
        airfoils = [airfoil for s in strips for airfoil in s["airfoils"]]
        # The inputs of a `section_model` for each strip: the name of its wing and its chord
        inputs = {"wing_name": onp.repeat([wing.name for wing in wings], n_strips), "chord": self.chord}
        self.airfoils = _AirfoilStack(airfoils, section_model, inputs)
        self.control_surfaces = [surfs for s in strips for surfs in s["surfaces"]]

        ### Properties of each wing. Those that are arrays are repeated for each of its strips.
        wing_of_strip = np.repeat(np.arange(len(wings)), n_strips)

        def repeat_wing_property(key):
            return np.array([p[key] for p in wing_properties])[wing_of_strip]

        self.AR_equal = repeat_wing_property("AR_equal")
        self.AR_opposite = repeat_wing_property("AR_opposite")
        self.end_plate_used = repeat_wing_property("end_plate_used")
        self.sweep_deg = repeat_wing_property("sweep_deg")
        self.spans_effective = [p["span_effective"] for p in wing_properties]
        self.oswalds_efficiencies = [p["oswalds_efficiency"] for p in wing_properties]

        ### Find strips with the same zero-lift angle of attack. This depends on the airfoil and the control surfaces. The
        # small effect of the Reynolds number is taken at the mean aerodynamic chord of the wing.
        representatives = []  # The first strip of each group
        groups = {}  # For the objects of a strip, the index of its group, or None if the angle is zero
        group_of_strip = []

        def find_group(wing: int, airfoil: Airfoil, surfaces: list) -> int | None:
            if _is_uncambered(airfoil, surfaces):
                return None
            for group, j in enumerate(representatives):
                others = self.control_surfaces[j]
                if (
                    wing == wing_of_strip[j]
                    and _are_known_to_be_equal(airfoil, airfoils[j])
                    and len(surfaces) == len(others)
                    and all(
                        _are_known_to_be_equal(getattr(a, key), getattr(b, key))
                        for a, b in zip(surfaces, others)
                        for key in ("deflection_deg", "hinge_point", "trailing_edge")
                    )
                ):
                    return group
            return len(representatives)

        for i, (wing, airfoil, surfaces) in enumerate(
            zip(wing_of_strip, airfoils, self.control_surfaces)
        ):
            objects = wing, id(airfoil), *map(id, surfaces)
            if objects not in groups:
                groups[objects] = find_group(wing, airfoil, surfaces)
                if groups[objects] == len(representatives):
                    representatives.append(i)
            group_of_strip.append(groups[objects])
        self.zero_lift_group = np.array(
            [len(representatives) if i is None else i for i in group_of_strip]
        )
        self.zero_lift_strips = np.array(representatives)
        self.zero_lift_chord = np.array(
            [wing_properties[wing_of_strip[i]]["MAC"] for i in representatives]
        )

        ### Find strips with the same lift slope of their section: that of the clean airfoil, as a flap shifts the zero-lift
        # angle of a section, but hardly the slope of its linear range. Also taken at the mean aerodynamic chord.
        slope_representatives: list[int] = []
        slope_groups: dict[tuple, int] = {}  # For the wing and the airfoil object of a strip, the index of its group
        slope_group_of_strip = []
        for i, (wing, airfoil) in enumerate(zip(wing_of_strip, airfoils)):
            objects = wing, id(airfoil)
            if objects not in slope_groups:
                slope_groups[objects] = next(
                    (
                        group
                        for group, j in enumerate(slope_representatives)
                        if wing == wing_of_strip[j] and _are_known_to_be_equal(airfoil, airfoils[j])
                    ),
                    len(slope_representatives),
                )
                if slope_groups[objects] == len(slope_representatives):
                    slope_representatives.append(i)
            slope_group_of_strip.append(slope_groups[objects])
        self.slope_group = np.array(slope_group_of_strip)
        self.slope_strips = np.array(slope_representatives)
        self.slope_chord = np.array(
            [wing_properties[wing_of_strip[i]]["MAC"] for i in slope_representatives]
        )

        ### The wake model of all wings: induced drag and influence on each other. See `AirplaneWake`.
        self.counts = [1.0] * len(wings)
        self.pair_states = [(1.0, {})]  # Set by `_pair_halves`
        after_wake = self._pair_halves(wings, wing_properties, strips, end_plate_factors, force=pair_force or {})
        if len(self.pair_states) > 1:  # `AeroBuildup` analyzes the wings in each state instead
            self.coupling = None  # (And no `wake`)
            self.needs_all_points = self.is_symmetric = False
            return
        # The T's on or off in this state (`trefftz_wake._junctions`)
        tees = {way[1:]: w for way, w in (pair_force or {}).items() if way[0] == "tee"}
        self.wake = AirplaneWake(
            wings, wing_properties, strips, self.slices, ends_outside=ends_outside, halves=after_wake and after_wake[0],
            pairs=after_wake and after_wake[2],
            chains=(*(after_wake[3] if after_wake else ([], [0.0] * len(wings), [])), self.chains_apart, tees) if self.chains_apart or tees else after_wake and after_wake[3],
        )
        if self.wake.tees_partial:  # Each T partly on here is a state of its own, at 0 and at 1, by its weight
            choices = [[(1 - w, {("tee", *key): 0.0}), (w, {("tee", *key): 1.0})] for key, w in self.wake.tees_partial]
            self.pair_states = [
                (c, {**(pair_force or {}), **{way: v for of_way in options for way, v in of_way.items()}}) for c, options in _states(choices)
            ]
            del self.wake
            self.coupling = None
            self.needs_all_points = self.is_symmetric = False
            return
        if after_wake:
            after_wake[1]()
        self.coupling = None
        if len(wings) > 1:
            # The wings' lifts change each other's angles of attack. With the lift slope of each strip, a * c / 2 per unit
            # airspeed (thin-airfoil theory and the 3D factor at Mach 0), this is a linear system, solved once here:
            # circulation = P @ circulation_without_interference. The strips answer the incidence as `aero_buildup` has
            # them answer it: its part equal on both sides spread by the lifting line (`AirplaneWake.spread_equal`), the
            # opposite part each strip by itself. (With each strip's own answer to all of it, a wash concentrated near
            # another wing's root vortex, as between two panels with a root gap, fed back at full strength: two panels
            # 10% of the chord apart had 5% more lift slope than the converged VLM, and 21% more at 2%.)
            from aerosandbox.library.aerodynamics.inviscid import CL_over_Cl

            F0 = (
                self.wake.F_lifting_line * self.wake.F_ratio_equal
                * CL_over_Cl(aspect_ratio=self.AR_equal, mach=0.0, sweep_deg=self.sweep_deg)
                / CL_over_Cl(aspect_ratio=self.AR_equal / self.end_plate_used, mach=0.0, sweep_deg=self.sweep_deg)
            )
            n = self.n_strips
            K = self.wake.wash[:n].T + self.wake.wash[n:].T / wide(F0)
            S = tall(0.5 * self.chord * 2 * np.pi * F0)
            # (The equal part of an incidence on both sides: (I + mirror) / 2 of it)
            mirror = np.eye(n)[self.mirror] if self.other_side is None else self.other_side
            equal = (np.eye(n) + mirror) / 2
            response = self.wake.spread_equal @ equal + (np.eye(n) - equal)
            self.coupling = np.linalg.solve(np.eye(n) - S * (response @ K), np.eye(n))

        # Whether every analysis of an airfoil needs all operating points, in their order. An airfoil's own method may
        # have a value for each point, such as where the boundary layer is tripped.
        self.needs_all_points = any(map(_has_own_aerodynamics, airfoils))

        # Whether the flow is symmetric if there is no sideslip, roll rate or yaw rate. If in doubt, this is False. Then,
        # both sides are analyzed at all points.
        self.is_symmetric = not self.needs_all_points and all(
            _is_symmetric(wing) for wing in wings
        )

    @staticmethod
    def _get_strips_of_wing(wing: Wing, properties: dict) -> dict:
        """
        Compute the properties of the strips of a wing, as arrays with a value or a row for each strip. `properties` are
        those of this same wing, from `_get_wing_properties()`: its frames are `wing._compute_frames()`, which depend on
        the placed wing's `_x_axis`.
        """
        ### First, those of the sections
        sections = properties["sections"]
        chords = properties["chords"]
        chords_a, chords_b = chords[sections], chords[sections + 1]
        vectors = properties["quarter_chords"][1:] - properties["quarter_chords"][:-1]
        vectors = vectors[sections]
        directions = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        _, yg, _ = wing._compute_frames_of_sections(sections, frames=properties["frames"])
        # Where the mean aerodynamic chord is, from the inner to the outer cross-section
        MAC_fractions = (chords_a + 2 * chords_b) / (3 * (chords_a + chords_b))
        aerodynamic_centers = wing.aerodynamic_center(per_section=True)[sections]

        ### Then, for each strip, the index of its section, whether it is the outer one, and its side
        sides = [1, -1] if wing.symmetric else [1]
        section, is_outer, side = [
            np.ravel(x)
            for x in np.meshgrid(
                np.arange(len(sections)), [False, True], sides, indexing="ij"
            )
        ]
        fractions = 0.5 + (2 * is_outer - 1) / 12**0.5
        a, b = chords_a[section], chords_b[section]
        chord = a + fractions * (b - a)
        area = properties["sectional_areas"][sections][section] * chord / (a + b)

        positions = properties["positions"]
        start, end = positions[sections][section], positions[sections + 1][section]
        if wing.symmetric:
            mean_side = side
        else:
            # In between 1 and -1 if a strip extends over the middle of a wing that is given from tip to tip
            # (|y| rounded within 1% of the chord, as the branch's tolerance for a point on the plane of symmetry: C-infinity
            # where a cross-section lies there, as in the middle of most such wings, and exact at 0 and beyond)
            middle, strip_end = (start + end) / 2, np.where(is_outer, end, start)
            mean_side = (_soft_abs(strip_end, 0.01 * chord) - _soft_abs(middle, 0.01 * chord)) / (strip_end - middle)

        # The mean of both strips, weighted by area, is the aerodynamic center of the section (moved along the chord below).
        aerodynamic_center = (
            aerodynamic_centers[section]
            + (fractions - MAC_fractions[section])[:, None] * vectors[section]
        )
        # The normal of the straight surface between the cross-sections, at the quarter chord of each strip. So the twist
        # counts as it is there, and two cross-sections give the same as many on the same surface.
        chord_vectors = wing._compute_points(1, frames=properties["frames"]) - stack_attribute(
            wing.xsecs, "xyz_le"
        )
        chord_vector_a, chord_vector_b = (
            chord_vectors[sections],
            chord_vectors[sections + 1],
        )
        chord_vector = chord_vector_a[section] + fractions[:, None] * (
            chord_vector_b[section] - chord_vector_a[section]
        )
        zg = np.cross(chord_vector, vectors[section]) * wing._span_sign()  # Up, as the frames
        zg = zg / np.linalg.norm(zg, axis=1, keepdims=True)
        yg = yg[section]
        xg = np.cross(yg, zg)
        # The neutral point moves along each strip's own chord: so a wing that a frame turned is the same as that wing
        # twisted, and the wake measures each strip's leading edge back from this point along the same chord.
        aerodynamic_center = (
            aerodynamic_center + properties["neutral_point_deviation"] * xg
        )
        direction = directions[section]

        # Both sides of a strip share its airfoil
        airfoils = {}
        for i, fraction in zip(sections[section], fractions):
            if (i, fraction) not in airfoils:
                airfoils[i, fraction] = _get_airfoil_between(
                    wing.xsecs[i], wing.xsecs[i + 1], fraction
                )

        mirror = np.stack([np.ones(len(side)), side, np.ones(len(side))], axis=1)
        surfaces = [wing.xsecs[i].control_surfaces for i in sections[section]]
        return {
            "side": side,
            "position": start + fractions * (end - start),
            # The section of each strip along the wing, and whether the strip is its outer (1) or inner (-1) one
            "xsec": sections[section],
            "gauss_fraction": fractions,
            "outer": 2.0 * is_outer - 1,
            "mean_side": mean_side,
            "airfoils": [airfoils[key] for key in zip(sections[section], fractions)],
            "surfaces": [
                surfs if s == 1 else [_mirror(surface) for surface in surfs]
                for surfs, s in zip(surfaces, side)
            ],
            "chord": chord,
            "chord_slope": (b - a) / np.linalg.norm(vectors[section], axis=1),
            "span": properties["sectional_spans"][sections][section] / 2,
            "area": area,
            "yz_direction": properties["sectional_directions"][sections][section],
            "tan_sweep": np.sum(direction * xg, axis=1)
            / np.sum(direction * yg, axis=1),
            "aerodynamic_center": aerodynamic_center * mirror,
            "xg": xg * mirror,
            "yg": yg * mirror,
            "zg": zg * mirror,
            "quarter_chord_direction": direction * mirror,
        }

    @staticmethod
    def pair_totals(wings: list[Wing], force: dict | None = None) -> tuple[list, list]:
        """
        Of each wing, how far it is a half of a wing drawn as two (`_pair_halves`: the sum of its pair weights), from the
        geometry alone, 0 for every wing if no two may pair; and each pair once, as (i, the end of i at the junction, w). For `AeroBuildup`, which treats a wing on one side on a
        fuselage as a fin, and a half as a wing on both sides.
        """
        n = len(wings)
        if sum(not w.symmetric and w._has_two_halves() is False for w in wings) < 2:
            return [0.0] * n, []
        wings = [_split_middle_section(wing) for wing in wings]
        properties = [WingStrips._get_wing_properties(wing, 1.0) for wing in wings]
        strips = [WingStrips._get_strips_of_wing(wing, p) for wing, p in zip(wings, properties)]
        probe = WingStrips.__new__(WingStrips)
        probe.slices = [slice(0, len(s["side"])) for s in strips]  # Only the sizes count
        probe.other_side = None
        probe.AR_equal = probe.AR_opposite = probe.aerodynamic_center = probe.xg = 0.0
        probe.oswalds_efficiencies = probe.spans_effective = [0.0] * n
        result = probe._pair_halves(wings, properties, strips, [1.0] * n, totals_only=True, force=force or {})
        return ([0.0] * n, []) if result is None else result

    def _pair_halves(self, wings: list[Wing], wing_properties: list[dict], strips: list[dict], end_plate_factors: list, totals_only: bool = False, force: dict | None = None):
        """
        Two wings on one side each that meet at the plane of symmetry (a wing drawn as a right and a left panel) are the
        halves of one wing, as one drawn from tip to tip: by the C1 weight w of that, the strips of each are paired with
        those of the other at the mirrored distance from the junction (for the split into the loads that are equal and
        opposite on both sides), and each takes the aspect ratios of the wing of both, with the lifting line's ratio of
        the group (`AirplaneWake`) fading to 1. w is the product of the C1 weights that an end of each lies on an end of
        the other (`trefftz_wake._touching`, as the wake's junctions), that both ends lie on y = 0 (within 1 % of the
        chord; 0 beyond 2 %), and that the wings lie on opposite sides. The ends that meet are the first of one wing and
        the last of the other (wings that run toward +y). w = 0 keeps the wings as they are.

        Sets the properties of the strips, and returns None if no wings may pair, else the weights of each wing's first and
        last ends being a root (for the spacing of its wake's panels, `AirplaneWake`) and the function that sets the
        wake's ratios and spreads once the wake is there.

        A pair that is partly the halves of one wing (0 < w < 1) is a blend of the states that it may be in, not one model
        with w in its equations: its junction off (two wings, with the weight 1 - the sum of w of the ways that its halves
        may meet, which add up to at most 1) or each way on (one wing), by w. `pair_states` has each state's weight and
        its weights of the ways ((i, j, whether i starts at the junction), i < j), and of the orientations of chains tip
        to tip (("orientation", i, j)), which `force` sets (`AeroBuildup` analyzes the wings in each state and blends the
        results). With w in the equations, the split of the loads into
        those equal and opposite on both sides, the bridge between the halves (w times the mean of both roots'
        circulation) and the wake's junction were each a mix of both models: a V of two Wings 1.6 % of the chord apart at
        its roots had 19 % more side force than both ends of the band, couple24's fins 50 % more (contact26, pair27).
        """
        force = {} if force is None else force
        self.chains_apart: list = []  # (i, j) of each chain's link off in this state, for the wake
        n = len(wings)
        one_sided = [not w.symmetric and p["has_two_halves"] is False for w, p in zip(wings, wing_properties)]
        # Symmetric wings whose root may lie away from the plane of symmetry (a winglet drawn as its own wing): such a
        # root on another symmetric wing's tip makes both one wing (a chain), by the same weight as the wake's junction.
        # From the values, as in every library (a root on the plane whose y is a tensor or a variable is on it, too)
        root_gaps = [_root_gap_weight(p) if w.symmetric else 0.0 for w, p in zip(wings, wing_properties)]
        rooted_off = [w.symmetric and not _is_zero_here(g) for w, g in zip(wings, root_gaps)]
        # Symmetric wings whose roots both lie on the plane and whose tips meet (a diamond drawn as two Wings): with their
        # mirror images, a closed loop, which chains tip to tip from the first (below). Which pairs may meet is decided from
        # the values, held: where `_touching`'s weight of j's tip on i's tip can be above 0 (within 2% of j's tip chord in
        # the y-z plane, and 1.1 times the mean of both tip chords along x). Without them, each was a group of its own, and
        # their coupling's loop gain passed 1 (multi32): a pole, CD 4.2 at a height of 0.28 of the chord.
        def tips_may_meet(*values):  # In any case of a batch: the weights of the others are 0
            if np.library_of(values) == "unsolved":  # (Without values, as a bare symbol of CasADi: no such chain)
                return False
            cases = [onp.asarray(v, dtype=float)[None] if np.library_of(v) is None else _get_cases(v) for v in values]
            if any(c is None for c in cases):  # (`jax.jit()`)
                return False
            a, b, c_a, c_b = cases
            x, y, z = (b - a).T
            return bool(onp.any((y**2 + z**2 < 4 * (0.01 * c_b) ** 2) & (x**2 < 1.21 * (0.5 * (c_a + c_b)) ** 2)))

        tips_meet = [
            (i, j)
            for i in range(n)
            for j in range(i + 1, n)
            if wings[i].symmetric and wings[j].symmetric and not (rooted_off[i] or rooted_off[j]) and hold(
                tips_may_meet, wing_properties[i]["quarter_chords"][-1], wing_properties[j]["quarter_chords"][-1],
                wing_properties[i]["chords"][-1], wing_properties[j]["chords"][-1],
                message="whether the tips of two symmetric wings, both rooted on the plane of symmetry, may meet",
            )
        ]
        chains_possible = (any(rooted_off) or bool(tips_meet)) and sum(1 for w in wings if w.symmetric) >= 2
        if sum(one_sided) < 2 and not chains_possible:
            return None
        # Whether an end of each lies on an end of the other (`trefftz_wake._touching`; the ends of the quarter-chord line
        # do not depend on the spacing of the panels)
        panels = {}
        for i in range(n):
            if one_sided[i] or (chains_possible and wings[i].symmetric):
                panels[i] = _WingPanels(wings[i], wing_properties[i], strips[i], N_PER_SIDE, False)
                panels[i].is_bridge = onp.zeros(panels[i].n) if not wings[i].symmetric else (onp.arange(panels[i].n) == panels[i].n - 1) * 1.0
        ends_of = {i: [(pn.left[0], pn.chord[0]), (pn.right[-1], pn.chord[-1])] for i, pn in panels.items() if one_sided[i]}

        def touching(i: int, end_i: int, j: int, end_j: int):
            # That end of each on that end of the other: two fins side by side touch at both ends, but meet at neither
            # as halves do (one's first end on the other's last)
            which = ("first", "last")
            values = [
                _touching(*ends_of[i][end_i], panels[j], at_its_ends=which[end_j]),
                _touching(*ends_of[j][end_j], panels[i], at_its_ends=which[end_i]),
            ]
            values = [v for v in values if not _are_known_to_be_equal(v, 0.0)]
            if not values:
                return 0.0
            return 1 - (1 - values[0]) * (1 - values[-1]) if len(values) > 1 else values[0]

        def on_plane(i: int, end: int):
            # By the signed gap of the end (`_root_gap`), so halves that overlap at the plane are on it; g |g| has its kink
            # at 0, where the step is flat to all orders
            p = wing_properties[i]
            g, c = _root_gap(p["leading_edges"][:, 1], end), p["chords"][end]
            return _smooth_step((4 - g * np.abs(g) / (0.01 * c) ** 2) / 3)

        partial: dict = {}  # Of each pair: its ways that meet partly, with their w
        mean_y = [np.mean(s["aerodynamic_center"][:, 1]) for s in strips]
        sizes = [sl.stop - sl.start for sl in self.slices]
        blocks = [[None] * n for _ in range(n)]
        total = [0.0] * n
        pair_weight: dict = {}
        ends = [[0.0, 0.0] for _ in range(n)]  # Of each wing: the weights of its first and of its last end being the root
        bridges: list = [[] for _ in range(n)]  # Of each wing: (w, the other half, its root, its chord)
        junctions: list = []
        mixed = {key: [0.0] * n for key in ("AR_equal", "AR_opposite", "end_plate_used", "neutral_point_deviation", "oswalds_efficiency", "span_effective", "sweep_deg", "MAC")}
        chains: list = []  # (i, j, w): j's root on i's tip, both symmetric
        chained = [0.0] * n  # Of each symmetric wing: the weight of its root being such a junction
        # Of each pair and chain, and each way that they meet: (i, j) with i < j, w, the wing whose strips count with -1 in
        # the wing of both (or None) and the fold weight of the wing of both (`trefftz_wake._fold_weight`, or None)
        entries: list = []
        links: list = []  # Of chains: (i, j, w, reverse, the fold weight of the junction)
        count_loss = [0.0] * n  # Of each wing: how much less it counts as a wing of its own (`counts`)
        for i in range(n):
            for j in range(n):
                if i == j or not (one_sided[i] and one_sided[j]):
                    continue
                cosine = -2 * mean_y[i] * mean_y[j] / (mean_y[i] ** 2 + mean_y[j] ** 2 + 1e-30)
                apart = _smooth_step((cosine - 0.5) / 0.4)
                # And each runs as the other's mirror image does, drawn toward +y (in the y-z plane, from its first end to its
                # last: d_j = (d_i,y, -d_i,z), the same for both ways), by the same step of the cosine: two parallel fins end
                # to end across the plane (one's root just below the other's tip, both within 1% of the chord of y = 0) lie
                # on opposite sides by their mean y, but are no halves of one wing, whose right side's mean normal is then 0
                # (the pair's lift ratio 0 / 0: nan33)
                d_i, d_j = (ends_of[k][1][0] - ends_of[k][0][0] for k in (i, j))
                runs = (d_i[1] * d_j[1] - d_i[2] * d_j[2]) / ((d_i[1] ** 2 + d_i[2] ** 2) * (d_j[1] ** 2 + d_j[2] ** 2) + 1e-30) ** 0.5
                apart = apart * _smooth_step((runs - 0.5) / 0.4)
                pi, pj = wing_properties[i]["positions"], wing_properties[j]["positions"]
                xi, xj = strips[i]["position"], strips[j]["position"]
                # Orientation 1: i starts at the junction, j ends there; 2: the other way
                w_1 = apart * on_plane(i, 0) * on_plane(j, -1) * touching(i, 0, j, 1)
                w_2 = apart * on_plane(i, -1) * on_plane(j, 0) * touching(i, 1, j, 0)
                if not (_is_zero_here(w_1) or _is_zero_here(w_2)):
                    # Both (two fins of a V that closes, whose roots meet and whose tips come within the junctions' band):
                    # the halves of one wing that meet where their ends are nearer, by shares of the squared distances
                    # between the ends of each way, d_2 / (d_1 + d_2) for the first. Where both may meet, the ends that meet
                    # exactly take all of it, so that the V of two wings is the V drawn as one symmetric wing (whose tips
                    # never join each other) at every angle; where both meet exactly (the V closed, two coincident fins),
                    # each way takes half. (With w_1 (1 - w_2), the V became two stacked fins as its tips came within 2 %
                    # of the chord: a NaN at a half angle of 0.23 degrees, D 22.0 N at 0.24, against 9.15 drawn as one.)
                    ends_i, ends_j = ends_of[i], ends_of[j]
                    d_1 = np.sum((ends_i[0][0] - ends_j[1][0]) ** 2)
                    d_2 = np.sum((ends_i[1][0] - ends_j[0][0]) ** 2)
                    tiny = 1e-30 * (ends_i[0][1] ** 2 + ends_j[1][1] ** 2)  # (Only where both are 0: half each)
                    share_1 = (d_2 + tiny) / (d_1 + d_2 + 2 * tiny)
                    w_1, w_2 = w_1 * (1 - w_2 * (1 - share_1)), w_2 * (1 - w_1 * share_1)
                for w, x, nodes, flip in (
                    (w_1, xi - pi[0], (pj[-1] - xj)[::-1], True),
                    (w_2, pi[-1] - xi, xj - pj[0], False),
                ):
                    way = (i, j, flip) if i < j else (j, i, not flip)
                    if way in force:
                        w = force[way]
                    elif i < j and not (_is_zero_here(w) or _is_zero_here(1 - w)) and len(x) == len(nodes):
                        partial.setdefault((i, j), []).append((way, w))
                    # Only halves with as many strips pair (a structural condition): the k-th strip from the junction of
                    # one with the k-th of the other, whatever their spans. So the pairing is constant, a mirror image's strip
                    # for each strip; interpolation at the mirrored distance would have a kink in the geometry wherever a
                    # strip passed one of the other half's (Peter, 2026-12-27: no kinks, C1 at least).
                    if _is_zero_here(w) or len(x) != len(nodes):
                        continue
                    M = onp.eye(len(x))[::-1]
                    blocks[i][j] = w * M if blocks[i][j] is None else blocks[i][j] + w * M
                    key = (min(i, j), max(i, j))
                    if i < j:
                        pair_weight[key] = pair_weight.get(key, 0.0) + w
                    total[i] = total[i] + w
                    if i < j:
                        junctions.append((i, 0 if flip else -1, w))  # Each pair once: i's end at the junction
                        entries.append(((i, j), w, frozenset(), []))
                        count_loss[i], count_loss[j] = count_loss[i] + w / 2, count_loss[j] + w / 2
                    ends[i][0 if flip else 1] = ends[i][0 if flip else 1] + w
                    if flip:  # i starts at the junction: its wake has the bridge from j's root (`_WingPanels`)
                        bridges[i].append((w, j, wing_properties[j]["quarter_chords"][-1], wing_properties[j]["chords"][-1]))
                    # The wing of both halves, from each one's own arrays, each from the junction (its root) to its tip
                    both = _pair_properties([_half(wing_properties[i], from_last=not flip), _half(wing_properties[j], from_last=flip)])
                    # A half's own sweep runs from its first cross-section to its last, the wing of both's from the root to the
                    # tip: for a half that ends at the junction, the wing of both's is taken the other way round, so that the
                    # blend between them does not pass through 0 (only tan^2 of either counts)
                    both = {**both, "sweep_deg": both["sweep_deg"] * (1 if flip else -1)}
                    for key in mixed:
                        mixed[key][i] = mixed[key][i] + w * (both[key] - wing_properties[i][key])
        # Chains: a symmetric wing j whose root lies on the tip of a symmetric wing i, by the wake's junction weight there:
        # the root is an end only with a gap at the plane of symmetry (`trefftz_wake._junctions`), and it lies on i's tip
        found = []  # (i, j, w, reverse, the fold weight of the junction)
        for j in range(n):
            if not (chains_possible and rooted_off[j]):
                continue
            pj = wing_properties[j]
            gap, c = root_gaps[j], pj["chords"][0]
            for i in range(n):
                if i == j or not wings[i].symmetric:
                    continue
                # j's root on i's tip; or j's tip on i's tip (a symmetric wing that 5.0's rule gives from its tip, such as a
                # winglet past vertical), by the joint's weight alone
                # The fold weight of the junction (`trefftz_wake._junction_fold`, on both sides)
                from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.trefftz_wake import _junction_fold

                qc_i, qc_j = wing_properties[i]["quarter_chords"], pj["quarter_chords"]
                folds = [_junction_fold(qc_i[-2], qc_i[-1], q) for q in (qc_j[1], qc_j[-2])]
                end_j = pj["quarter_chords"][-1]
                on_root = gap * _touching(pj["quarter_chords"][0], c, panels[i], at_its_ends="tips")
                on_tip = _touching(end_j, pj["chords"][-1], panels[i], at_its_ends="tips")
                if not (_is_zero_here(on_root) or _is_zero_here(on_tip)):
                    # Both ends of j on i's tip (j shorter than the band, as a C-wing's vertical part at a small height):
                    # j joins at the end nearer i's tip, by the halves' shares of the squared distances (above), so that
                    # an end on it exactly takes all of it (cwing41: else j was reached at both ends, in no chain)
                    d_root, d_tip = (np.sum((q - qc_i[-1]) ** 2) for q in (qc_j[0], end_j))
                    tiny = 1e-30 * (c**2 + pj["chords"][-1] ** 2)
                    share = (d_tip + tiny) / (d_root + d_tip + 2 * tiny)
                    on_root, on_tip = on_root * (1 - on_tip * (1 - share)), on_tip * (1 - on_root * share)
                for at_root, touch, fold in ((True, on_root, folds[0]), (False, on_tip, folds[1])):
                    found.append((i, j, _unless_folded_back(touch, wing_properties[i], pj, at_root), not at_root, fold))
        for i, j in tips_meet:  # j's tip on i's tip, both roots on the plane: the loop closes at both roots
            from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.trefftz_wake import _junction_fold

            qc_i, pj = wing_properties[i]["quarter_chords"], wing_properties[j]
            touch = _touching(pj["quarter_chords"][-1], pj["chords"][-1], panels[i], at_its_ends="tips")
            # Not where both lie on each other in the y-z plane (a biplane of no gap: one plate, by the stacked rule; a
            # tandem in one plane): the loop, folded back onto itself, has no wing of all (NaN)
            touch = _unless_folded_back(touch, wing_properties[i], pj, False)
            found.append((i, j, touch, True, _junction_fold(qc_i[-2], qc_i[-1], pj["quarter_chords"][-2])))
        # A link that is partial here is a state of its own (`pair_states`), at 0 and at 1: with its weight w in the
        # equations, the 3D factor of the chained wing was own + w (of all - own), a blend of a factor, not of results, and
        # a winglet moved off the tip had CD 0.59 times the band's ends beyond them, Cn 0.52 times (offtip30). Without
        # values (`jax.jit()`, a batch of `vmap`, CasADi's bare symbols), the weight in the formulas, as on the base: there
        # both states are built, and the one off of wings in pieces, whose ends coincide, is singular (NaN times its
        # weight 0). Off, the wake's junction there is off too (`trefftz_wake._junctions`' `apart`), as the winglet
        # apart; on, the wake's root lies on the tip (`_snapped`)
        links_partial = []
        for x, (i, j, w, reverse, fold) in enumerate(found):
            way = ("chain", i, j, reverse)
            if way in force:
                found[x] = (i, j, force[way], reverse, fold)
                if force[way] == 0.0 and not reverse:
                    self.chains_apart.append((i, j))
            elif _has_values(w) and not (_is_zero_here(w) or _is_zero_here(1 - w)):
                links_partial.append((way, w))
        found = [link for link in found if not _is_zero_here(link[2])]
        into = [[w for _, j, w, reverse, _ in found if j == m and not reverse] for m in range(n)]  # Of each wing's root
        orientations: dict = {}  # Of each pair of wings tip to tip: its ways whose orientation is partial here, by weight
        for i, j, w, reverse, fold in found:
            if reverse and rooted_off[i]:
                # Tip to tip, where i's root lies off the plane too (a wing on a fuselage's side), the joint is found from
                # both wings: the chain starts at the root nearer the plane, as `_root_gap` takes a wing's root, by the
                # junctions' band (`_root_gap_weight`: 0 up to 1% of i's root chord nearer, 1 from 2% on), and only at
                # roots on no other wing's tip (a wing joined at both ends, as a box's fin, is in no chain: `_add_chains`).
                # A chain that reaches i at its root goes on from i's tip into j's, whichever root is nearer the plane: a
                # C-wing drawn as three Wings (the fin's root on the main wing's tip, the top part's tip on the fin's) is
                # then one wing of all, as drawn as one Wing. (With i's root taken, the top part was a group of its own,
                # and the feedback between both groups (`coupling`) had a loop gain up to 1.65 where its tip met the fin's:
                # a pole, CD 2.2 at a height of 0.46 of the chord, fold38.)
                # Where that orientation is partial, a state of its own (`pair_states`), in every library: the chain's
                # wing of all may be degenerate (a joined wing folded back to its root), and its aspect ratios blended with
                # the wing's own by a partial weight gave a negative 3D factor, a NaN of its power 0.2. Both ways of a pair
                # are one choice: they are never both above 0 (d above 1% of i's root chord, or below -1% of j's), so
                # without values (`jax.jit()`, a batch of `vmap`) it has three states, neither way or one, not four.
                free = 1.0  # i's root on no other wing's tip
                for w_root in into[i]:
                    free = free * (1 - w_root)
                d, c = wing_properties[j]["root_gap"] - wing_properties[i]["root_gap"], wing_properties[i]["chords"][0]
                orientation = _smooth_step((d * np.abs(d) / (0.01 * c) ** 2 - 1) / 3)
                way = ("orientation", i, j)
                if way in force:
                    orientation = force[way]
                elif not (_is_zero_here(orientation) or _is_zero_here(1 - orientation) or _is_zero_here(free)):
                    orientations.setdefault((min(i, j), max(i, j)), []).append((way, orientation))
                if _is_zero_here(orientation) and _is_zero_here(1 - free):  # (Its link is 0, also in a state without values)
                    continue
                w = w * (1 - (1 - orientation) * free) if into[i] else w * orientation
                for w_root in into[j]:
                    w = w * (1 - w_root)
                if _is_zero_here(w):
                    continue
            links.append((i, j, w, reverse, fold))
        for i, j, w, reverse in self._add_chains(links, wing_properties, total, count_loss, mixed, entries):
            key = (min(i, j), max(i, j))
            pair_weight[key] = pair_weight.get(key, 0.0) + w
            chains.append((i, j, w, reverse))
            # The spacing of j's panels is that of a section after a fold (as the split panels of the wing of all have it,
            # whatever the fold), by w. The plain panels of the wing of all, across the junction, are those of
            # `trefftz_wake._joined_plain`. (Tip to tip, j's root is the end of the wing of all only as far as it has a gap
            # at the plane: on the plane it is a root, spaced as one, and the loop closes there, `trefftz_wake._Wake`.)
            chained[j] = chained[j] + (w * (0.0 if _is_zero_here(root_gaps[j]) else root_gaps[j]) if reverse else w)
        # The states (`_states`): of each pair, off or each way on; of several pairs, every combination
        choices = []
        for ways in [*partial.values(), *orientations.values()]:  # (Of a pair tip to tip: neither way, or one)
            off = 1.0
            for _, w in ways:
                off = off - w
            choices.append([(off, {way: 0.0 for way, _ in ways})] + [(w, {other: 1.0 if other == way else 0.0 for other, _ in ways}) for way, w in ways])
        choices += [[(1 - w, {way: 0.0}), (w, {way: 1.0})] for way, w in links_partial]
        states = [(c, {way: w for of_way in options for way, w in of_way.items()}) for c, options in _states(choices)]
        self.pair_states = states
        # By the values (`_is_zero_here`), as in every library: chains whose segments all have the weight 0 (a box, whose
        # links meet at the fin from both ends) pair nothing, also where these weights are tensors or variables
        if all(_is_zero_here(t) for t in total):
            return None
        if totals_only:
            return total, junctions
        if len(states) > 1:
            return None
        for i in range(n):
            # Each wing's own block (the mirror images of a symmetric wing's strips)
            identity = (np.eye(self.n_strips)[self.mirror] if self.other_side is None else self.other_side)[self.slices[i], self.slices[i]]
            blocks[i][i] = identity * (1 - total[i]) if one_sided[i] else identity  # (Chains of symmetric wings keep their mirror images)
        self.other_side = _join_blocks(blocks, self.slices)
        of_strips = lambda values: np.concatenate([v * np.ones(m) for v, m in zip(values, sizes)])
        self.AR_equal = self.AR_equal + of_strips(mixed["AR_equal"])
        self.AR_opposite = self.AR_opposite + of_strips(mixed["AR_opposite"])
        self.end_plate_used = self.end_plate_used + of_strips(mixed["end_plate_used"])
        self.sweep_deg = self.sweep_deg + of_strips(mixed["sweep_deg"])
        # The Reynolds number of the zero-lift angles: at the mean aerodynamic chord of the wing of both
        wing_of_rep = onp.searchsorted(onp.cumsum(sizes), onp.asarray(self.zero_lift_strips), side="right")
        self.zero_lift_chord = self.zero_lift_chord + np.concatenate([np.reshape(mixed["MAC"][int(m)] + 0.0 * self.zero_lift_chord[0], (1,)) for m in wing_of_rep]) if len(wing_of_rep) else self.zero_lift_chord
        wing_of_rep = onp.searchsorted(onp.cumsum(sizes), onp.asarray(self.slope_strips), side="right")
        self.slope_chord = self.slope_chord + np.concatenate([np.reshape(mixed["MAC"][int(m)] + 0.0 * self.slope_chord[0], (1,)) for m in wing_of_rep])
        self.aerodynamic_center = self.aerodynamic_center + tall(of_strips(mixed["neutral_point_deviation"])) * self.xg
        for i in range(n):  # The wake takes the strips' points from these
            if not _are_known_to_be_equal(total[i], 0.0):
                strips[i]["aerodynamic_center"] = strips[i]["aerodynamic_center"] + mixed["neutral_point_deviation"][i] * strips[i]["xg"]
        self.oswalds_efficiencies = [e + d for e, d in zip(self.oswalds_efficiencies, mixed["oswalds_efficiency"])]
        for i in range(n):  # The wake's 3D factors at Mach 0 (`AirplaneWake`, of wings that fold) take the pair's too
            if not _are_known_to_be_equal(total[i], 0.0):
                wing_properties[i] = {**wing_properties[i], **{key: wing_properties[i][key] + mixed[key][i] for key in ("AR_equal", "AR_opposite", "sweep_deg")}}
        self.spans_effective = [e + d for e, d in zip(self.spans_effective, mixed["span_effective"])]
        # Of each wing: how much it counts as a wing of its own, where the components' spans are compared (the
        # fuselages' induced drag, `AeroBuildup.run`): each half of a pair counts as half of the wing of both
        self.counts = [1 - t for t in count_loss]
        # The panels of each half are spaced as a symmetric wing's side (dense at the tip only)
        halves = [
            (ends[i][0], ends[i][1], bridges[i]) if one_sided[i] and not all(_are_known_to_be_equal(e, 0.0) for e in ends[i]) else None
            for i in range(n)
        ]
        return halves, lambda: self._pair_wake(n, sizes), pair_weight, (chains, chained, entries)

    @staticmethod
    def _add_chains(links: list, wing_properties: list, total: list, count_loss: list, mixed: dict, entries: list) -> list[tuple]:
        """
        The wings of chains (`_pair_halves`: symmetric wings, each with its root, or for `reverse` its tip, on the tip of the
        one before) act as one wing: every run of consecutive links (a segment) is a wing of its own, by the weight W of
        its links all joining and those at its ends not, W = prod(w inside) prod(1 - w at its ends). So the weights of
        the segments that hold a wing and of that wing alone add up to 1, and a wing whose links are 0 is alone. A wing
        given from its tip ends its segments.

        Returns the links that the wake takes, (i, j, w, reverse), each by the weight of the segments that hold it. This is
        its own weight, but where two links lead to one wing (a box's fin, joined at both ends), which no segment holds
        both: by their own weights, a box among other chains, or in some airplanes of a batch of `vmap()`, had links of
        weight 1 in no chain (CD -0.024 instead of 0.039 for a box of three wings).
        """
        n = len(wing_properties)
        into = [[x for x, link in enumerate(links) if link[1] == m] for m in range(n)]
        out_of = [[x for x, link in enumerate(links) if link[0] == m] for m in range(n)]
        segments = []

        def extend(path: list):
            segments.append(list(path))
            last = links[path[-1]]
            if not last[3]:  # (After a reversed wing, the chain ends)
                for x in out_of[last[1]]:
                    if x not in path:
                        extend(path + [x])

        for x in range(len(links)):
            extend([x])
        of_segments = [0.0] * len(links)
        for path in segments:
            members = [links[path[0]][0]] + [links[x][1] for x in path]
            weight = 1.0
            for x in path:
                weight = weight * links[x][2]
            on_path = set(path)
            for m in members:  # The links that touch the segment from outside
                for x in into[m] + out_of[m]:
                    if x not in on_path:
                        weight = weight * (1 - links[x][2])
            for x in path:
                of_segments[x] = of_segments[x] + weight
            joint = {key: wing_properties[members[0]][key] for key in ("quarter_chords", "leading_edges", "chords", "sectional_areas", "sectional_MACs", "has_span")}
            for x in path:
                p, reverse = wing_properties[links[x][1]], links[x][3]
                order = (lambda a: a[::-1]) if reverse else (lambda a: a)
                joint = {key: np.concatenate([joint[key], order(p[key])[1:]], axis=0) for key in ("quarter_chords", "leading_edges", "chords")} | {
                    key: np.concatenate([joint[key], order(p[key])]) for key in ("sectional_areas", "sectional_MACs")
                } | {"has_span": onp.concatenate([joint["has_span"], order(p["has_span"])])}
            both = _pair_properties([joint, joint])
            k = len(members)
            for m in members:
                total[m] = total[m] + weight
                count_loss[m] = count_loss[m] + weight * (1 - 1 / k)
                for key in mixed:
                    # Where W is 0, the wing of all in this way may be degenerate (folded back on itself): its properties
                    # do not count there, also not as NaN
                    mixed[key][m] = mixed[key][m] + np.where(weight > 0, weight * (both[key] - wing_properties[m][key]), 0.0)
            flipped = frozenset(links[x][1] for x in path if links[x][3])
            entries.append((tuple(members), weight, flipped, [links[x][4] for x in path]))
        if all(len(i) <= 1 for i in into):
            return [link[:4] for link in links]
        return [(i, j, w, reverse) for (i, j, _, reverse, _), w in zip(links, of_segments) if not _is_zero_here(w)]

    def _pair_wake(self, n: int, sizes: list) -> None:
        """The wake's part of `_pair_halves`: the spread over the wing of all members of each pair or chain
        (`trefftz_wake._Wake.pair_spread`), in place of each one's own, by its weight."""
        for members, w, parts in self.wake.pair_spread:
            offsets = onp.cumsum([0] + [sizes[m] for m in members])
            for name, part in zip(("spread_equal", "spread_ruled"), parts):
                matrix = getattr(self.wake, name)
                blocks = [[None] * n for _ in range(n)]
                for x, a in enumerate(members):
                    for y, b in enumerate(members):
                        own = matrix[self.slices[a], self.slices[b]]
                        blocks[a][b] = w * (part[offsets[x] : offsets[x + 1], offsets[y] : offsets[y + 1]] - own)
                setattr(self.wake, name, matrix + _join_blocks(blocks, self.slices))

    @staticmethod
    def _get_wing_properties(wing: Wing, end_plate_factor) -> dict:
        """Compute the properties of a wing as a whole, and arrays with those of its cross-sections and sections."""
        ##### Compute general wing properties
        has_two_halves = _two_halves(wing)
        frames = wing._compute_frames()  # Once per wing: all that follows uses these
        quarter_chords = wing._compute_points(0.25, frames=frames)
        leading_edges = stack_attribute(wing.xsecs, "xyz_le")
        chords = stack_attribute(wing.xsecs, "chord")
        end_chords = [chords[0], chords[-1]]
        sweep_of = lambda root, tip: np.arcsind((tip[0] - root[0]) / np.linalg.norm(tip - root))
        if wing.symmetric or has_two_halves is True or np.library_of(end_chords) == "unsolved":
            wing_taper = wing.taper_ratio()
            # The sweep by which the quarter-chord line has a kink in the middle. A wing on one side has none, and neither
            # has an oblique wing: seen from the other end, as in the mirror image, its sweep has the opposite sign.
            sweeps = [sweep_of(root, tip) for root, tip in wing._get_roots_and_tips(quarter_chords)]
        else:
            # No end of this wing is the root, so take the wider one: its mirror image, which starts at the other end, has
            # the same drag. min / max = (sum - |difference|) / (sum + |difference|), with |difference| rounded within the
            # branch's tolerance, 1% of the chord (`_soft_abs`), so that equal end chords are no kink (Peter, 2026-12-27)
            # (With both ends pointed, both are known zeros of the drawing (`_both_ends_pointed`), and so is min: the
            # taper is 0, as with one pointed end.)
            total = end_chords[0] + end_chords[1]
            tolerance = _tolerance(chords)
            difference = _soft_abs(end_chords[1] - end_chords[0], tolerance)
            wing_taper = (total - difference) / (total + difference + _both_ends_pointed(chords) * tolerance)
            sweeps = [sweep_of(quarter_chords[0], quarter_chords[-1])]
            if has_two_halves is not False:
                # Those of the wing of two halves, by its weight (`_two_halves`), so that neither jumps where an end
                # crosses the plane of symmetry (`Wing.taper_ratio()` and `Wing._get_roots_and_tips()` do)
                halves = [sweep_of(root, tip) for root, tip in wing._get_roots_and_tips(quarter_chords)]
                wing_taper = _blend(has_two_halves, wing.taper_ratio(), wing_taper)
                sweeps = [_blend(has_two_halves, a, sweeps[0]) for a in halves]
        # For the lift slope, only the size of the sweep counts: it takes the tangent of this squared. So with one half,
        # its sign may stay: then it is smooth at zero, also in its second derivatives, which the absolute value would set
        # to zero there. With two, the root mean square of the halves' sweeps: the same as |sweep| for two that mirror
        # each other, and C-infinity where one half's sweep is 0 and the other's is not, which the mean of |sweep| is not
        # (Peter, 2026-12-27: no kinks). (Its one kink, where all are 0, meets only tan^2(sweep).)
        wing_sweep = sweeps[0] if len(sweeps) == 1 else square_root(sum(sweep**2 for sweep in sweeps) / len(sweeps))
        kink_sweep = sum(sweeps) / len(sweeps) * (wing.symmetric or has_two_halves)

        ##### Compute the wing span properties
        # As `wing.span(type="yz", per_section=True)`, from the quarter chords above: across the untwisted chord
        vectors = quarter_chords[1:] - quarter_chords[:-1]
        vectors = (
            vectors[:, [1, 2]]
            if wing._x_axis is None
            else wing._project_on_span_plane(vectors)
        )
        sectional_spans = square_root(np.sum(vectors**2, axis=1))
        half_span = np.sum(sectional_spans)
        # The positions of the cross-sections along the wing, from its middle
        positions = (
            np.concatenate([np.zeros(1), np.cumsum(sectional_spans)]) - half_span / 2
        )
        ##### Compute the wing area properties
        sectional_areas = sectional_spans * (chords[1:] + chords[:-1]) / 2
        half_area = np.sum(sectional_areas)
        # The gap at the root of a symmetric wing (`_root_gap`)
        tolerance = _tolerance(chords)
        span_inboard_to_YZ_plane = _root_gap(leading_edges[:, 1]) if wing.symmetric else 0
        wing_MAC = np.sum(wing._get_sectional_MACs() * sectional_areas) / half_area
        area_inboard_to_YZ_plane = span_inboard_to_YZ_plane * wing_MAC

        y, z = quarter_chords[:, 1], quarter_chords[:, 2]
        n_halves = 2 if wing.symmetric else 1  # If this is 1, `half_span` is the span
        span = cos_squared_dihedral = relative_AR_equal = relative_AR_opposite = None
        end_plate_used = None  # The end-plate factor in the aspect ratios below

        has_span = onp.array([wing._section_has_span(i) for i in range(len(chords) - 1)], dtype=bool)
        if wing.symmetric or has_two_halves is not False:
            ### The two halves influence each other. This depends on the dihedral, and on whether the loads on both halves
            # are equal (e.g., lift) or opposite (e.g., due to sideslip or roll rate).
            if wing.symmetric:
                widths = _get_widths(y, sectional_spans, has_span)
                end_plate = 1
            else:
                # Find the dihedral relative to the line from tip to tip. This is 0 for an oblique wing that is banked.
                dy, dz = y[-1] - y[0], z[-1] - z[0]
                tip_distance = nonzero(square_root(dy**2 + dz**2))
                y, z = (
                    (y * dy + z * dz) / tip_distance,
                    (z * dy - y * dz) / tip_distance,
                )
                # Only a fin has an end plate at the fuselage, also if it is tilted across the plane of symmetry.
                end_plate = 1 + (end_plate_factor - 1) * (dz / tip_distance) ** 2
                # Each half from the middle (position 0): y at the positions max(position, 0) and min(position, 0), so the
                # other half's cross-sections are at the middle, rounded within the tolerance (`_hinge`): C-infinity where
                # a cross-section lies in the middle (`_split_middle_section`), and exact there
                if has_span.all():
                    # (Within no more than half of the sections next to each cross-section, `_node_widths`, so that
                    # every cross-section off the middle is exact)
                    near = _node_widths(positions)
                    rounding = tolerance * near / (tolerance + near)
                    y_right = _hat_weights(_hinge(positions, rounding), positions) @ y
                    y_left = _hat_weights(-_hinge(-positions, rounding), positions) @ y
                else:  # A step in the chord (a section without a span) is a step in y as well
                    y_middle = interpolation_matrix(np.zeros(1), positions) @ y
                    y_right, y_left = np.where(positions > 0, y, y_middle), np.where(positions < 0, y, y_middle)
                widths = (
                    _get_widths(y_right, sectional_spans, has_span)
                    + _get_widths(y_left[::-1], sectional_spans[::-1], has_span[::-1])[::-1]
                )
            unfolded_spans = square_root(widths**2 + (z[1:] - z[:-1]) ** 2)
            half_span = np.sum(unfolded_spans)

            cos_squared_dihedral = (
                np.sum(widths**2 / nonzero(unfolded_spans)) / half_span
            )
            relative_AR_equal, relative_AR_opposite = _relative_aspect_ratios_of_a_vee(
                cos_squared_dihedral=cos_squared_dihedral,
                gap=2 * span_inboard_to_YZ_plane / half_span,
            )

            # Half of a gap at the root counts as a part of the wing, as there is usually a fuselage that carries lift.
            # This fades out if the wing is vertical, as with twin fins.
            carryover = 0.5 * cos_squared_dihedral
            span = n_halves * (half_span + span_inboard_to_YZ_plane * carryover)
            span = span * end_plate**0.5
            area = n_halves * (half_area + area_inboard_to_YZ_plane * carryover)
            aspect_ratio = span**2 / area
            AR_equal = aspect_ratio * relative_AR_equal
            AR_opposite = aspect_ratio * relative_AR_opposite
            end_plate_used = end_plate
            # The added number keeps the derivative finite if the wing is vertical.
            span_effective = (
                span * (relative_AR_equal * (cos_squared_dihedral + 1e-6)) ** 0.5
            )

        if not wing.symmetric and has_two_halves is not True:
            span_effective_one_sided = np.sum(sectional_spans) * end_plate_factor**0.5
            aspect_ratio_one_sided = span_effective_one_sided**2 / half_area
            values = [span_effective_one_sided] + 3 * [aspect_ratio_one_sided] + [end_plate_factor]
            if has_two_halves is not False:  # It depends on optimization variables, or an end is near the plane
                values = [
                    _blend(has_two_halves, a, b)
                    for a, b in zip(
                        (span_effective, aspect_ratio, AR_equal, AR_opposite, end_plate_used), values
                    )
                ]
            span_effective, aspect_ratio, AR_equal, AR_opposite, end_plate_used = values

        # The inviscid span efficiency, since the profile drag already includes the viscous drag due to lift.
        oswalds_efficiency = _inviscid_span_efficiency(
            taper_ratio=wing_taper,
            aspect_ratio=aspect_ratio,
            sweep_deg=kink_sweep,
        )

        ### Model for the neutral point movement due to lifting-line unsweep near centerline (`_neutral_point_deviation`)
        neutral_point_deviation_due_to_unsweep = _neutral_point_deviation(AR_equal, kink_sweep, wing_taper, wing_MAC)

        # The cosine and the sine of the dihedral of each section
        sectional_directions = (
            np.stack([y[1:] - y[:-1], z[1:] - z[:-1]], axis=1)
            / nonzero(sectional_spans)[:, None]
        )

        return {
            "MAC": wing_MAC,
            "sweep_deg": wing_sweep,
            "span": span,
            "span_effective": span_effective,
            "oswalds_efficiency": oswalds_efficiency,
            "AR_equal": AR_equal,
            "AR_opposite": AR_opposite,
            "end_plate_used": end_plate_used,
            "relative_AR_equal": relative_AR_equal,
            "relative_AR_opposite": relative_AR_opposite,
            "cos_squared_dihedral": cos_squared_dihedral,
            "neutral_point_deviation": neutral_point_deviation_due_to_unsweep,
            "has_two_halves": has_two_halves,
            "positions": positions,
            "chords": chords,
            "quarter_chords": quarter_chords,
            "leading_edges": leading_edges,
            "root_gap": span_inboard_to_YZ_plane,
            "frames": frames,
            # The indices of the sections that have a span
            "sections": onp.flatnonzero(has_span),
            "has_span": has_span,
            "sectional_areas": sectional_areas,
            "sectional_MACs": wing._get_sectional_MACs(),
            "sectional_spans": sectional_spans,
            "sectional_directions": sectional_directions,
        }

    @staticmethod
    def _get_self_drag_matrices(wing: dict, strips: dict) -> tuple:
        """Compute the blocks of `self_drag` and `self_drag_one_sided` for one wing, from its properties and strips."""
        n = len(strips["side"])
        one_sided = np.ones((n, n)) / (
            np.pi * wing["oswalds_efficiency"] * wing["span_effective"] ** 2
        )
        if wing["cos_squared_dihedral"] is None:
            return None, one_sided

        # As for the self-downwash, there is no interaction between equal and opposite loads. The equal loads have a
        # vertical and a horizontal part. For halves that are straight, both follow from the load along the normal, and
        # any share of the two gives the same drag. In nonplanar wings, such as one with winglets, the vertical part
        # counts, except if the wing is almost vertical, as with twin fins. (Both have the same share at 67 degrees.)
        C, S = wing["cos_squared_dihedral"], 1 - wing["cos_squared_dihedral"]
        vertical_share = C / (C**2 + 0.03 * S**2)
        horizontal_share = 0.03 * S / (C**2 + 0.03 * S**2)

        side = strips["mean_side"]
        cos, sin = strips["yz_direction"][:, 0], strips["yz_direction"][:, 1]
        if wing["has_two_halves"] is not False:
            sin = (
                sin * side
            )  # The sections all point from the first tip to the last one, not outwards.
        two_halves = (
            (
                vertical_share * tall(cos) @ wide(cos)
                + horizontal_share * tall(sin) @ wide(sin)
            )
            / wing["relative_AR_equal"]
            + tall(side) @ wide(side) / wing["relative_AR_opposite"]
        ) / (np.pi * wing["oswalds_efficiency"] * wing["span"] ** 2)
        if wing["has_two_halves"] is not True:
            return _blend(wing["has_two_halves"], two_halves, 0), _blend(wing["has_two_halves"], 0, one_sided)
        return two_halves, None


def _two_halves(wing: Wing) -> bool | Array:
    """
    Whether a wing with `symmetric=False` runs from one side of the airplane to the other (`Wing._has_two_halves()`), as
    a C-infinity weight of the geometry: 0 unless its ends lie on opposite sides of the plane of symmetry, 1 if both lie
    beyond 2% of the mean of its end chords from it, and `_flat_step` between 1% and 2% (the branch's tolerance for a point on that
    plane, as in `_pair_halves`). So an end that crosses the plane makes no jump between the wing of two halves and the
    wing on one side (Peter, 2026-12-27: no kinks, nor jumps). False for a symmetric wing, and for one known to be on one
    side, and True if the weight is known to be 1; the formulas of both are blended by it (`_blend`) otherwise. The
    answer given to a copy of the wing for one state (`Wing._has_two_halves_given`, `AeroBuildup`'s blend of both, which
    analyzes a wing of numbers or of an optimization in each state instead) is exactly that answer.
    """
    known = wing._has_two_halves()
    if known is False or wing._has_two_halves_given is not None:  # (A state of `AeroBuildup`'s blend: exactly that)
        return known
    y_a, y_b = wing.xsecs[0].xyz_le[1], wing.xsecs[-1].xyz_le[1]
    tolerance = _tolerance(stack_attribute(wing.xsecs, "chord"))
    beyond = lambda y: _flat_step(y / tolerance - 1)
    weight = beyond(-y_a) * beyond(y_b) + beyond(y_a) * beyond(-y_b)
    if known is True and np.is_number(weight) and float(weight) == 1:
        return True
    return weight


def _root_gap(y: Array, end: int | None = None) -> Scalar:
    """
    The gap at the root of a symmetric wing (or of a half given apart), from the y of its cross-sections' leading edges:
    the root's distance from the plane of symmetry, outward, so negative where the two halves overlap (Peter Sharpe's
    rule, 2026-12-27: by the root's y, with no minimum of |y|, whose kink an optimizer would meet). The root is the end
    nearer the plane, and outward is the side of the other end: from the geometry's values (of an optimization, at its
    initial guess), held, so that a wing drawn from its tip or on the left side has the same gap. The leading edge is
    where the root is placed, and where the wake decides whether the halves join (`trefftz_wake._junctions`); the
    quarter chord of a twisted root swings sideways off the plane where dihedral tilts the axis of the twist.

    With `end` (0 or -1), the same signed distance of that end: the root's gap, or the tip's |y|.
    """
    first, last = y[0], y[-1]
    root_is_first = hold(
        lambda first, last: np.where(np.abs(first) <= np.abs(last), 1.0, 0.0),
        first,
        last,
        message="which end of a wing is its root, the one nearer the plane of symmetry",
    )
    root = root_is_first * first + (1 - root_is_first) * last
    tip = root_is_first * last + (1 - root_is_first) * first
    side = hold(
        lambda tip: np.where(tip < 0, -1.0, 1.0),
        tip,
        message="on which side of the plane of symmetry a wing lies",
    )
    return side * (root if end is None else y[end])


def _tolerance(chords: Array) -> Scalar:
    """
    The branch's tolerance for a point on a line or a plane: 1% of a wing's chord, here the mean of its end chords: the
    same for a symmetric wing and for its halves drawn apart, and not 0 for a pointed tip. Where both ends are pointed
    (`_both_ends_pointed`), the mean of the end chords is 0, so it is 1% of the mean of all its cross-sections' chords.
    """
    ends = 0.005 * (chords[0] + chords[-1])
    pointed = _both_ends_pointed(chords)
    if np.is_number(pointed) and float(pointed) == 0:
        return ends
    return ends + pointed * 0.01 * np.mean(chords)


def _on_trace(points: list, width: Scalar, line: Array, junction_first: bool) -> Scalar:
    """
    How far all these points lie on a wing's quarter-chord line (its points, n x 3) in the y-z plane, whatever x, other
    than all at its end where the junction is (its first point, or with `junction_first` False its last): of each, 1
    within `width` of the line, 0 beyond twice it, and C-infinity between (`_touching`'s step in the y-z plane, from the
    squared distance to each segment, which is C1); over the line's segments by their union, as `_touching`; over the
    points by their product; less the product over the points of the same step of the distance to that end, which is
    part of the line, so that the result is >= 0. Where the nearest point of the line to each point is that end (a part
    shorter than the band, as a C-wing's vertical part at a small height), it is exactly 0: the end's term is its
    segment's own, clipped there (cwing41). Where any point lies beyond twice `width` of that end, it is the product
    alone, exactly: a point near the end that lies along the line (a cross-section near a tandem's tips) still counts
    as on it (int41; referee36 B1).
    """
    a, d = line[:-1], line[1:] - line[:-1]
    end, at = (0, 0.0) if junction_first else (-1, 1.0)
    on, at_end = 1.0, 1.0
    for p in points:
        t = np.clip(((p[1] - a[:, 1]) * d[:, 1] + (p[2] - a[:, 2]) * d[:, 2]) / (d[:, 1] ** 2 + d[:, 2] ** 2 + 1e-30), 0, 1)
        yz2 = (p[1] - a[:, 1] - t * d[:, 1]) ** 2 + (p[2] - a[:, 2] - t * d[:, 2]) ** 2
        yz2_end = (p[1] - a[end, 1] - at * d[end, 1]) ** 2 + (p[2] - a[end, 2] - at * d[end, 2]) ** 2
        off = 1 - _smooth_step((4 - np.concatenate([yz2, np.reshape(yz2_end, (1,))]) / width**2) / 3)  # (In one call)
        on, at_end = on * (1 - np.prod(off[:-1])), at_end * (1 - off[-1])
    return on - at_end


def _folded_back(p_i: dict, p_j: dict, j_at_root: bool) -> Scalar:
    """
    Whether a chain from i's tip to an end of j (its root, or with `j_at_root` False its tip) folds back onto itself: the
    rest of j lies on i's quarter-chord line in the y-z plane, or the rest of i on j's (`_on_trace`, by their union),
    whatever x. The wing of all then runs back along its own trace, and has no direction in the y-z plane at the junction
    (NaN): two wings in one plane one behind the other whose tips meet (a tandem; referee36 B1), or a biplane of no gap.
    Within twice the band in which ends touch (`_touching`: 2% of a chord, 0 beyond 4%), so that it is 1 wherever such
    wings' ends can touch: with the same band, a tandem 1.5% of a chord apart took the folded chain by a quarter.
    """
    qc_i, qc_j = p_i["quarter_chords"], p_j["quarter_chords"]
    rest_i = [qc_i[k] for k in range(len(qc_i) - 1)]
    rest_j = [qc_j[k] for k in (range(1, len(qc_j)) if j_at_root else range(len(qc_j) - 1))]
    on_i = _on_trace(rest_j, 2 * _tolerance(p_j["chords"]), qc_i, junction_first=False)
    on_j = _on_trace(rest_i, 2 * _tolerance(p_i["chords"]), qc_j, junction_first=j_at_root)
    return 1 - (1 - on_i) * (1 - on_j)


def _unless_folded_back(touch: Scalar, p_i: dict, p_j: dict, j_at_root: bool) -> Scalar:
    """A chain's weight from i's tip to an end of j, times 1 - `_folded_back` where both are above 0 at the values."""
    if _is_zero_here(touch):
        return touch
    folded = _folded_back(p_i, p_j, j_at_root)
    return touch if _is_zero_here(folded) else touch * (1 - folded)


def _both_ends_pointed(chords: Array) -> Scalar | Array:
    """
    1.0 if both end chords of a wing are 0, else 0.0: a known zero of the drawing, as a section without span is
    (`Wing._section_has_span()`), decided from the values of the geometry (of an optimization, at its initial guess) and
    held (`np._dispatch.hold()`), so that a width built on the end chords is never 0 for a legal wing.
    """
    return hold(
        lambda first, last: np.where((first == 0) & (last == 0), 1.0, 0.0),
        chords[0],
        chords[-1],
        message="whether both ends of a wing are pointed (chord 0)",
    )


def _blend(weight, a, b):
    """a by the weight and b by 1 - weight (`_two_halves`): a for True, b for False."""
    if weight is True or weight is False:
        return a if weight else b
    return weight * a + (1 - weight) * b


def _root_gap_weight(p: dict) -> Scalar:
    """
    How far a symmetric wing's root is an end, with a gap at the plane of symmetry, as `trefftz_wake._junctions` has it:
    the C-infinity weight of its signed gap g (`_root_gap`), 0 up to 1% of its root chord, 1 from 2% on.
    """
    g, c = p["root_gap"], p["chords"][0]
    return _smooth_step((g * np.abs(g) / (0.01 * c) ** 2 - 1) / 3)


def _half(p: dict, from_last: bool) -> dict:
    """The arrays of a wing on one side (`WingStrips._get_wing_properties`) as a half of a wing, from its root to its tip."""
    order = (lambda a: a[::-1]) if from_last else (lambda a: a)
    return {key: order(p[key]) for key in ("quarter_chords", "leading_edges", "chords", "sectional_areas", "sectional_MACs", "has_span")}


def _pair_properties(halves: list[dict]) -> dict:
    """
    The properties of a wing whose halves are given apart (`_half`, each from its root to its tip), as
    `WingStrips._get_wing_properties` computes them for a symmetric wing, with the sums over one half replaced by those
    over both: so two halves that mirror each other give those of the symmetric wing (to rounding), with each half's own
    frames, also at the root.
    """
    widths = [
        _get_widths(
            h["quarter_chords"][:, 1], 2 * h["sectional_areas"] / nonzero(h["chords"][1:] + h["chords"][:-1]), h["has_span"]
        )
        for h in halves
    ]
    dz = [h["quarter_chords"][1:, 2] - h["quarter_chords"][:-1, 2] for h in halves]
    unfolded = [square_root(w**2 + d**2) for w, d in zip(widths, dz)]
    half_spans = [np.sum(u) for u in unfolded]
    half_span = sum(half_spans) / 2  # Of a mean half
    cos_squared_dihedral = sum(np.sum(w**2 / nonzero(u)) for w, u in zip(widths, unfolded)) / sum(half_spans)
    gaps = [_root_gap(h["leading_edges"][:, 1]) for h in halves]  # Each half's, as above
    areas = [np.sum(h["sectional_areas"]) for h in halves]
    MAC = sum(np.sum(h["sectional_MACs"] * h["sectional_areas"]) for h in halves) / sum(areas)
    relative_AR_equal, relative_AR_opposite = _relative_aspect_ratios_of_a_vee(
        cos_squared_dihedral=cos_squared_dihedral,
        gap=sum(gaps) / half_span,
    )
    carryover = 0.5 * cos_squared_dihedral
    span = sum(s + g * carryover for s, g in zip(half_spans, gaps))
    area = sum(a + g * MAC * carryover for a, g in zip(areas, gaps))
    aspect_ratio = span**2 / area
    taper = sum(h["chords"][-1] / h["chords"][0] for h in halves) / len(halves)
    sweeps = []
    for h in halves:
        root, tip = h["quarter_chords"][0], h["quarter_chords"][-1]
        sweeps.append(np.arcsind((tip[0] - root[0]) / np.linalg.norm(tip - root)))
    kink_sweep = sum(sweeps) / len(sweeps)
    sweep = square_root(sum(x**2 for x in sweeps) / len(sweeps))  # As `_get_wing_properties`
    return {
        "MAC": MAC,
        "sweep_deg": sweep,
        "AR_equal": aspect_ratio * relative_AR_equal,
        "AR_opposite": aspect_ratio * relative_AR_opposite,
        "end_plate_used": 1.0,  # A wing of two halves has no end plate (`_get_wing_properties`)
        "span_effective": span * (relative_AR_equal * (cos_squared_dihedral + 1e-6)) ** 0.5,
        "oswalds_efficiency": _inviscid_span_efficiency(taper_ratio=taper, aspect_ratio=aspect_ratio, sweep_deg=kink_sweep),
        "neutral_point_deviation": _neutral_point_deviation(aspect_ratio * relative_AR_equal, kink_sweep, taper, MAC),
    }


def _neutral_point_deviation(aspect_ratio: Scalar | Array, kink_sweep: Scalar | Array, taper: Scalar | Array, MAC: Scalar | Array) -> Scalar | Array:
    """
    How far the neutral point of a wing lies behind its strips' sectional aerodynamic centers [m]: a fit to the vortex
    lattice for flat wings (see /studies/AeroBuildup_LL_unsweep_calibration), the lifting line's unsweep near the plane of
    symmetry and, at low aspect ratios, the load's shift toward the leading edge. The aspect ratio is the wing's effective
    one for its lift, that of the flat wing with the same lift slope (`_relative_aspect_ratios_of_a_vee`): so twin fins
    far apart take each fin's, not that of both as one wing.
    """
    a = aspect_ratio / (aspect_ratio + 2)
    s = np.radians(kink_sweep)
    t = np.exp(-taper)
    return -(((3.557726 ** (a**2.8443985)) * ((((s * a) + (t * 1.9149417)) + -1.4449639) * s)) + (a + -0.89228547)) * -0.16073418 * MAC


def _chord_axis(wing: Wing) -> np.ndarray:
    """The direction of a wing's untwisted chord, in geometry axes: the x-axis, unless a frame turned the wing."""
    return np.array([1.0, 0.0, 0.0]) if wing._x_axis is None else wing._x_axis


def _mirror(surface: ControlSurface) -> ControlSurface:
    """Return the control surface on the left side of a symmetric wing."""
    if surface.symmetric:
        return surface
    surface = surface.copy()
    surface.deflection_deg = -surface.deflection_deg
    return surface


def _split_middle_section(wing: Wing) -> Wing:
    """
    If a wing from tip to tip has no cross-section in the middle, add one, so that no strip is on both sides.

    This takes the middle one of its sections, since their positions may depend on optimization variables. If the halves
    of a wing differ, its middle can be elsewhere, which `mean_side` allows for.
    """
    i = (
        len(wing.xsecs) // 2 - 1
    )  # The section between the two cross-sections in the middle
    if wing._has_two_halves() is False or len(wing.xsecs) % 2 == 1:
        return wing
    end = wing.xsecs[i + 1].copy()
    end.control_surfaces = []  # These belong to the next section
    section = Wing(xsecs=[wing.xsecs[i], end]).subdivide_sections(2)
    # The middle's airfoil is the blend that the strips take there, so that both halves get the strips of the section.
    # It is that airfoil itself if the two are known to be equal; arrays of PyTorch and JAX, which a tree copies, are not.
    section.xsecs[1].airfoil = _get_airfoil_between(wing.xsecs[i], end)
    wing = wing.copy()
    wing.xsecs = wing.xsecs[:i] + section.xsecs[:-1] + wing.xsecs[i + 1 :]
    return wing


def _get_widths(y, spans, has_span) -> np.ndarray:
    """
    Compute the width of each section of half a wing, from the positions of its cross-sections, from root to tip: how far
    it extends the range of y that the wing covers so far. A section that folds back over the wing, as in a box wing, adds
    height, but no width. A section without a span (`has_span`, a step in the chord, as `Wing._section_has_span()`
    decides by structure) adds neither: its width is exactly 0, with no rounding of a width of 0.

    The range's ends are running maxima and minima, max(so far, y) = so far + max(y - so far, 0), with each max rounded
    (`_hinge`) within 1% of the section's span (the branch's 1% tolerance, of the size of what turns): C-infinity where a
    section turns from outward to inward, as a vertical winglet does (Peter, 2026-12-27: no kinks), and exact for any
    section more than 0.6 degrees from vertical. Plain numbers beyond the rounding take the exact max(x, 0), so that a
    graph has no rounding's terms where it cannot act.
    """
    rounding = 0.01 * spans

    def ramp(x, i):
        if np.is_number(x) and np.is_number(rounding[i]) and abs(float(x)) >= float(rounding[i]):
            return max(float(x), 0.0)
        return _hinge(x, rounding[i])

    high = low = y[0]
    widths = []
    for i in range(1, len(y)):
        if not has_span[i - 1]:
            widths.append(0 * y[i])
            continue
        outward, inward = ramp(y[i] - high, i - 1), ramp(low - y[i], i - 1)
        high, low = high + outward, low - inward
        widths.append(outward + inward)
    return np.stack([w + 0 * y[0] for w in widths])


def _is_zero(x) -> bool:
    """
    Return whether a number, or all of an array, is known to be zero (`np.known_value()`): also a part of an array of
    unknowns, such as the y of a fin that `translate()` placed at an unknown x. A tensor whose value is zero is not: what
    follows from it has derivatives by it.
    """
    value = x if np.is_number(x) else np.known_value(x) if np.library_of(x) == "unsolved" else None
    return value is not None and bool(np.all(value == 0))


def _is_uncambered(airfoil: Airfoil, control_surfaces: list[ControlSurface]) -> bool:
    """Return whether an airfoil is known to have no camber, and no deflected control surfaces."""
    return (
        all(_is_zero(surf.deflection_deg) for surf in control_surfaces)
        and np.is_number(airfoil.__dict__)
        and not _has_own_aerodynamics(airfoil)  # That may have lift anyway
        and np.allclose(airfoil.local_camber(), 0)
    )


def _is_symmetric(wing: Wing) -> bool:
    """
    Return whether a wing in symmetric flow is known to have symmetric loads.

    `Wing.is_entirely_symmetric()` is about the shape of the wing instead: it is True for a fin with a deflected rudder.
    """
    if wing.symmetric:
        return all(
            surf.symmetric or _is_zero(surf.deflection_deg)
            for xsec in wing.xsecs
            for surf in xsec.control_surfaces
        )
    if wing._x_axis is not None and not _is_zero(wing._x_axis[1]):
        return False  # A frame turned its chords out of the XZ plane
    return all(
        _is_zero(xsec.xyz_le[1])
        and _is_zero(xsec.twist_deg)
        and _is_uncambered(xsec.airfoil, xsec.control_surfaces)
        for xsec in wing.xsecs
    )


def _join_blocks(blocks: list[list], slices: list[slice]):
    """Join the blocks of a matrix, with a block for each pair of wings. Those that are None are zero."""
    sizes = [s.stop - s.start for s in slices]
    return np.concatenate(
        [
            np.concatenate(
                [
                    np.zeros((m, n)) if block is None else block
                    for block, n in zip(row, sizes)
                ],
                axis=1,
            )
            for row, m in zip(blocks, sizes)
        ],
        axis=0,
    )
