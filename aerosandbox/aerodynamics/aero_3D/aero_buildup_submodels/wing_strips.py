from itertools import pairwise

import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.wing_wake import (
    WingWake,
    tall,
    wide,
)
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import (
    _AirfoilStack,
    _has_own_aerodynamics,
)
from aerosandbox.geometry import Airfoil, ControlSurface, Wing
from aerosandbox.library.aerodynamics.inviscid import (
    _inviscid_span_efficiency,
    _relative_aspect_ratios_of_a_vee,
)


class WingStrips:
    """
    All that AeroBuildup needs to know about the geometry of the wings of an airplane, as arrays over their strips.

    Each wing section has two strips, at the points of Gauss-Legendre quadrature over its span. So, their sums are exact
    for cubic functions, such as the roll damping of a tapered section: chord * y * y. The inner strip has the airfoil of
    the inner cross-section, and the outer strip that of the outer one.

    The order of the strips is by wing, then by section and strip from root to tip, and then by side: if the wing is
    symmetric, the right side of each strip comes before its left side.

    Nothing here depends on the operating point. In an optimization with a fixed geometry, all of this is a constant.
    """

    def __init__(self, wings: list[Wing], end_plate_factors: list):
        """
        Compute the geometry of the strips.

        Parameters
        ----------
        wings : list[Wing]
            The wings.
        end_plate_factors : list
            For each wing, the factor by which fuselages raise its effective aspect ratio [-]. Only used for wings that
            are not symmetric.
        """
        rows = []  # A dictionary for each strip
        self.slices = []  # The strips of each wing
        wing_properties = []

        for wing, end_plate_factor in zip(wings, end_plate_factors):
            first = len(rows)
            wing_properties.append(self._get_wing_properties(wing, end_plate_factor))
            for row in self._get_strips_of_wing(wing, wing_properties[-1]):
                row["wing"] = len(wing_properties) - 1
                row["mirror"] = len(rows) + (row["side"] if wing.symmetric else 0)
                rows.append(row)
            self.slices.append(slice(first, len(rows)))

        def stack(key):
            return np.array([row[key] for row in rows])

        def stack_vectors(key):
            return [np.array([row[key][i] for row in rows]) for i in range(3)]

        ### Properties of each strip
        self.n_strips = len(rows)
        self.mirror = stack("mirror")  # The index of the strip on the other side
        self.side = stack("side")  # 1 on the right side, -1 on the left side
        self.chord = stack("chord")  # [m]
        self.span = stack("span")  # [m]
        self.area = stack("area")  # [m^2]
        self.aerodynamic_center = stack_vectors("aerodynamic_center")  # [m]
        # The local frame, in geometry axes. It is left-handed on the left side.
        self.xg = stack_vectors("xg")
        self.yg = stack_vectors("yg")
        self.zg = stack_vectors("zg")
        self.quarter_chord_direction = stack_vectors("quarter_chord_direction")
        self.tan_sweep = np.dot(
            self.quarter_chord_direction, self.xg, manual=True
        ) / np.dot(self.quarter_chord_direction, self.yg, manual=True)
        self.airfoils = _AirfoilStack([row["airfoil"] for row in rows])
        self.control_surfaces = [row["control_surfaces"] for row in rows]

        ### Properties of each wing. Those that are arrays are repeated for each of its strips.
        def repeat_wing_property(key):
            return np.array([wing_properties[row["wing"]][key] for row in rows])

        self.AR_equal = repeat_wing_property("AR_equal")
        self.AR_opposite = repeat_wing_property("AR_opposite")
        self.sweep = repeat_wing_property("sweep")
        self.spans_effective = [p["span_effective"] for p in wing_properties]
        self.oswalds_efficiencies = [p["oswalds_efficiency"] for p in wing_properties]

        ### Find strips with the same zero-lift angle of attack. This depends on the airfoil and the control surfaces. The
        # small effect of the Reynolds number is taken at the mean aerodynamic chord of the wing.
        representatives = []  # The first strip of each group
        groups = []  # For each strip, the index of its group, or None if the angle is zero
        for i, row in enumerate(rows):
            if _is_uncambered(row["airfoil"], row["control_surfaces"]):
                groups.append(None)
                continue
            for group, j in enumerate(representatives):
                if (
                    row["wing"] == rows[j]["wing"]
                    and _are_equal(row["airfoil"], rows[j]["airfoil"])
                    and len(row["control_surfaces"]) == len(rows[j]["control_surfaces"])
                    and all(
                        _are_equal(getattr(a, key), getattr(b, key))
                        for a, b in zip(
                            row["control_surfaces"], rows[j]["control_surfaces"]
                        )
                        for key in ("deflection", "hinge_point", "trailing_edge")
                    )
                ):
                    groups.append(group)
                    break
            else:
                groups.append(len(representatives))
                representatives.append(i)
        self.zero_lift_group = np.array(
            [len(representatives) if group is None else group for group in groups]
        )
        self.zero_lift_strips = np.array(representatives)
        self.zero_lift_chord = np.array(
            [wing_properties[rows[i]["wing"]]["MAC"] for i in representatives]
        )

        ### The induced drag that each wing causes on itself: `lift @ matrix @ lift / dynamic_pressure`, where the matrix
        # has a row and a column for each strip. For wings that are not symmetric, the lift is a vector here.
        self.self_drag, self.self_drag_one_sided = [
            _join_blocks(
                [
                    [
                        self._get_self_drag_matrix(i, wing_properties[i], rows)
                        if i == j and wing.symmetric == symmetric
                        else None
                        for j in range(len(wings))
                    ]
                    for i, wing in enumerate(wings)
                ],
                self.slices,
            )
            for symmetric in (True, False)
        ]

        ### The influence of the wings on each other. See `WingWake`.
        if len(wings) > 1:
            wakes = [WingWake(wing) for wing in wings]
            pairs = [[(a, b) if a is not b else None for b in wakes] for a in wakes]
            velocities = [
                [pair and pair[0].velocity_influence(pair[1]) for pair in row]
                for row in pairs
            ]
            self.velocity_influence = [
                _join_blocks(
                    [[block and block[i] for block in row] for row in velocities],
                    self.slices,
                )
                for i in range(3)
            ]
            self.drag_influence = _join_blocks(
                [
                    [pair and pair[0].drag_influence(pair[1]) for pair in row]
                    for row in pairs
                ],
                self.slices,
            )

        # Whether every analysis of an airfoil needs all operating points, in their order. An airfoil's own method may
        # have a value for each point, such as where the boundary layer is tripped.
        self.needs_all_points = any(
            _has_own_aerodynamics(row["airfoil"]) for row in rows
        )

        # Whether the flow is symmetric if there is no sideslip, roll rate or yaw rate. If in doubt, this is False. Then,
        # both sides are analyzed at all points.
        self.is_symmetric = not self.needs_all_points and all(
            _is_symmetric(wing) for wing in wings
        )

    @staticmethod
    def _get_strips_of_wing(wing: Wing, properties: dict) -> list[dict]:
        """Compute the properties of each strip of a wing."""
        rows = []
        aerodynamic_centers = wing.aerodynamic_center(_sectional=True)
        section_areas = wing.area(_sectional=True)

        for sect_id in range(len(wing.xsecs) - 1):
            if not wing._section_has_span(sect_id):
                continue

            a, b = wing.xsecs[sect_id], wing.xsecs[sect_id + 1]
            chord_sum = a.chord + b.chord
            xg, yg, zg = wing._compute_frame_of_section(sect_id)
            quarter_chord_vector = (
                properties["quarter_chords"][sect_id + 1]
                - properties["quarter_chords"][sect_id]
            )
            quarter_chord_direction = quarter_chord_vector / np.linalg.norm(
                quarter_chord_vector
            )
            for sign, xsec in [(-1, a), (1, b)]:
                span_fraction = 0.5 + sign / 12**0.5
                chord = a.chord + span_fraction * (b.chord - a.chord)
                # The mean of both strips, weighted by area, is the aerodynamic center of the section.
                aerodynamic_center = (
                    aerodynamic_centers[sect_id]
                    + (span_fraction - (a.chord + 2 * b.chord) / (3 * chord_sum))
                    * quarter_chord_vector
                    + np.array([properties["neutral_point_deviation"], 0, 0])
                )
                for side in [1, -1] if wing.symmetric else [1]:
                    row = {
                        "side": side,
                        "airfoil": xsec.airfoil,
                        "control_surfaces": a.control_surfaces
                        if side == 1
                        else [_mirror(surface) for surface in a.control_surfaces],
                        "chord": chord,
                        "span": properties["sectional_spans"][sect_id] / 2,
                        "area": section_areas[sect_id] * chord / chord_sum,
                        "yz_direction": properties["sectional_directions"][sect_id],
                    }
                    for key, vector in (
                        ("aerodynamic_center", aerodynamic_center),
                        ("xg", xg),
                        ("yg", yg),
                        ("zg", zg),
                        ("quarter_chord_direction", quarter_chord_direction),
                    ):
                        row[key] = [vector[0], side * vector[1], vector[2]]
                    rows.append(row)
        return rows

    @staticmethod
    def _get_wing_properties(wing: Wing, end_plate_factor) -> dict:
        """Compute the properties of a wing as a whole, and lists with those of its sections."""
        ##### Compute general wing properties
        wing_MAC = wing.mean_aerodynamic_chord()
        wing_taper = wing.taper_ratio()
        wing_sweep = wing.mean_sweep_angle()

        xsec_quarter_chords = [
            wing._compute_xyz_of_WingXSec(
                index=i,
                x_nondim=0.25,
                z_nondim=0,
            )
            for i in range(len(wing.xsecs))
        ]

        ##### Compute the wing span properties
        sectional_spans = wing.span(
            type="yz",
            include_centerline_distance=False,
            _sectional=True,
        )
        half_span = sum(sectional_spans)
        span_inboard_to_YZ_plane = np.inf
        for quarter_chord in xsec_quarter_chords:
            span_inboard_to_YZ_plane = np.minimum(
                span_inboard_to_YZ_plane, np.abs(quarter_chord[1])
            )

        ##### Compute the wing area properties
        xsec_chords = [xsec.chord for xsec in wing.xsecs]
        sectional_chords = [
            (inner_chord + outer_chord) / 2
            for inner_chord, outer_chord in zip(xsec_chords[1:], xsec_chords[:-1])
        ]
        sectional_areas = [
            span * chord for span, chord in zip(sectional_spans, sectional_chords)
        ]
        half_area = sum(sectional_areas)
        area_inboard_to_YZ_plane = span_inboard_to_YZ_plane * wing_MAC

        if wing.symmetric:
            ### The two halves influence each other. This depends on the dihedral, and on whether the loads on both halves
            # are equal (e.g., lift) or opposite (e.g., due to sideslip or roll rate).
            section_ends = list(pairwise(xsec_quarter_chords))

            # A section that folds back over the wing, as in a box wing, adds height, but no width.
            y_min = y_max = xsec_quarter_chords[0][1]
            widths, unfolded_spans = [], []
            for a, b in section_ends:
                y_min_new, y_max_new = np.minimum(y_min, b[1]), np.maximum(y_max, b[1])
                widths.append((y_max_new - y_max) + (y_min - y_min_new))
                unfolded_spans.append(
                    (widths[-1] ** 2 + (b[2] - a[2]) ** 2 + 1e-100) ** 0.5
                )
                y_min, y_max = y_min_new, y_max_new
            half_span = sum(unfolded_spans)

            cos_squared_dihedral = (
                sum(width**2 / span for width, span in zip(widths, unfolded_spans))
                / half_span
            )
            relative_AR_equal, relative_AR_opposite = _relative_aspect_ratios_of_a_vee(
                cos_squared_dihedral=cos_squared_dihedral,
                gap=2 * span_inboard_to_YZ_plane / half_span,
            )

            # Half of a gap at the root counts as a part of the wing, as there is usually a fuselage that carries lift.
            # This fades out if the wing is vertical, as with twin fins.
            carryover = 0.5 * cos_squared_dihedral
            span = 2 * (half_span + span_inboard_to_YZ_plane * carryover)
            area = 2 * (half_area + area_inboard_to_YZ_plane * carryover)
            aspect_ratio = span**2 / area
            AR_equal = aspect_ratio * relative_AR_equal
            AR_opposite = aspect_ratio * relative_AR_opposite
            # The added number keeps the derivative finite if the wing is vertical.
            span_effective = (
                span * (relative_AR_equal * (cos_squared_dihedral + 1e-6)) ** 0.5
            )

        else:
            span_effective = half_span * end_plate_factor**0.5
            aspect_ratio = span_effective**2 / half_area
            AR_equal = AR_opposite = aspect_ratio
            span = cos_squared_dihedral = None
            relative_AR_equal = relative_AR_opposite = None

        # The inviscid span efficiency, since the profile drag already includes the viscous drag due to lift.
        oswalds_efficiency = _inviscid_span_efficiency(
            taper_ratio=wing_taper,
            aspect_ratio=aspect_ratio,
            sweep=wing_sweep,
        )

        ### Model for the neutral point movement due to lifting-line unsweep near centerline
        # See /studies/AeroBuildup_LL_unsweep_calibration
        a = aspect_ratio / (aspect_ratio + 2)
        s = np.radians(wing_sweep)
        t = np.exp(-wing_taper)
        neutral_point_deviation_due_to_unsweep = (
            -(
                (
                    (
                        (3.557726 ** (a**2.8443985))
                        * ((((s * a) + (t * 1.9149417)) + -1.4449639) * s)
                    )
                    + (a + -0.89228547)
                )
                * -0.16073418
            )
            * wing_MAC
        )

        # The cosine and the sine of the dihedral of each section
        sectional_directions = [
            [(b[axis] - a[axis]) / (section_span + 1e-100) for axis in (1, 2)]
            for (a, b), section_span in zip(
                pairwise(xsec_quarter_chords), sectional_spans
            )
        ]

        return {
            "MAC": wing_MAC,
            "sweep": wing_sweep,
            "span": span,
            "span_effective": span_effective,
            "oswalds_efficiency": oswalds_efficiency,
            "AR_equal": AR_equal,
            "AR_opposite": AR_opposite,
            "relative_AR_equal": relative_AR_equal,
            "relative_AR_opposite": relative_AR_opposite,
            "cos_squared_dihedral": cos_squared_dihedral,
            "neutral_point_deviation": neutral_point_deviation_due_to_unsweep,
            "quarter_chords": xsec_quarter_chords,
            "sectional_spans": sectional_spans,
            "sectional_directions": sectional_directions,
        }

    def _get_self_drag_matrix(self, index: int, wing: dict, rows: list[dict]):
        """Compute the block of `self_drag` or `self_drag_one_sided` for one wing, from its properties."""
        rows = rows[self.slices[index]]
        n = len(rows)
        if wing["cos_squared_dihedral"] is None:  # The wing is not symmetric.
            return np.ones((n, n)) / (
                np.pi * wing["oswalds_efficiency"] * wing["span_effective"] ** 2
            )

        # As for the self-downwash, there is no interaction between equal and opposite loads. The equal loads have a
        # vertical and a horizontal part. For halves that are straight, both follow from the load along the normal, and
        # any share of the two gives the same drag. In nonplanar wings, such as one with winglets, the vertical part
        # counts, except if the wing is almost vertical, as with twin fins. (Both have the same share at 67 degrees.)
        C, S = wing["cos_squared_dihedral"], 1 - wing["cos_squared_dihedral"]
        vertical_share = C / (C**2 + 0.03 * S**2)
        horizontal_share = 0.03 * S / (C**2 + 0.03 * S**2)

        side = np.array([row["side"] for row in rows])
        cos, sin = [
            np.array([row["yz_direction"][i] for row in rows]) for i in range(2)
        ]
        return (
            (
                vertical_share * tall(cos) @ wide(cos)
                + horizontal_share * tall(sin) @ wide(sin)
            )
            / wing["relative_AR_equal"]
            + tall(side) @ wide(side) / wing["relative_AR_opposite"]
        ) / (np.pi * wing["oswalds_efficiency"] * wing["span"] ** 2)


def _mirror(surface: ControlSurface) -> ControlSurface:
    """Return the control surface on the left side of a symmetric wing."""
    if surface.symmetric:
        return surface
    surface = surface.copy()
    surface.deflection = -surface.deflection
    return surface


def _is_zero(x) -> bool:
    """Return whether a number, or all of an array, is known to be zero. For optimization variables, this is False."""
    return x.is_zero() if np.is_casadi_type(x) else bool(np.all(x == 0))


def _are_equal(a, b) -> bool:
    """Return whether two objects are known to be equal. For different optimization variables, this is False."""
    if a is b:
        return True
    if np.is_casadi_type(getattr(a, "__dict__", a)) or np.is_casadi_type(
        getattr(b, "__dict__", b)
    ):
        return False
    return bool(np.all(a == b)) if np.shape(a) == np.shape(b) else False


def _is_uncambered(airfoil: Airfoil, control_surfaces: list[ControlSurface]) -> bool:
    """Return whether an airfoil is known to have no camber, and no deflected control surfaces."""
    return (
        all(_is_zero(surf.deflection) for surf in control_surfaces)
        and not np.is_casadi_type(airfoil.__dict__)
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
            surf.symmetric or _is_zero(surf.deflection)
            for xsec in wing.xsecs
            for surf in xsec.control_surfaces
        )
    return all(
        _is_zero(xsec.xyz_le[1])
        and _is_zero(xsec.twist)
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
