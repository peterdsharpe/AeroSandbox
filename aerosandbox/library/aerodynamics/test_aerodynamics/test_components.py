import pytest

from aerosandbox.library.aerodynamics.components import (
    CDA_control_linkage,
    CDA_control_surface_gaps,
    CDA_perpendicular_sheet_metal_joint,
    CDA_protruding_bolt_or_rivet,
)

ALL_DOCUMENTED_JOINT_KINDS = [
    "butt_joint_with_inside_joiner",
    "butt_joint_with_inside_weld",
    "butt_joint_with_outside_joiner",
    "butt_joint_with_outside_weld",
    "lap_joint_forward_facing_step",
    "lap_joint_backward_facing_step",
    "lap_joint_forward_facing_step_with_bevel",
    "lap_joint_backward_facing_step_with_bevel",
    "lap_joint_forward_facing_step_with_rounded_bevel",
    "lap_joint_backward_facing_step_with_rounded_bevel",
    "flush_lap_joint_forward_facing_step",
    "flush_lap_joint_backward_facing_step",
]


@pytest.mark.parametrize("kind", ALL_DOCUMENTED_JOINT_KINDS)
def test_all_documented_sheet_metal_joint_kinds_are_valid(kind):
    """
    Every `kind` listed in the docstring should be accepted.

    Notably, "lap_joint_forward_facing_step_with_rounded_bevel" used to raise
    ValueError due to a typo ('lap joint_...') in the internal lookup table.
    """
    CDA = CDA_perpendicular_sheet_metal_joint(
        joint_width=1.0,
        sheet_metal_thickness=0.001,
        kind=kind,
    )
    assert CDA > 0


def test_sheet_metal_joint_rounded_bevel_value():
    CDA = CDA_perpendicular_sheet_metal_joint(
        joint_width=2.0,
        sheet_metal_thickness=0.001,
        kind="lap_joint_forward_facing_step_with_rounded_bevel",
    )
    assert CDA == pytest.approx(0.04 * 2.0 * 0.001)


def test_sheet_metal_joint_invalid_kind_raises():
    with pytest.raises(ValueError):
        CDA_perpendicular_sheet_metal_joint(
            joint_width=1.0,
            sheet_metal_thickness=0.001,
            kind="not_a_joint",
        )


@pytest.mark.parametrize(
    "Re_l, linkage_length, is_covered, is_top, CDA",
    [
        (27500, 0.055, True, False, 0.001011),
        (42500, 0.085, False, True, 0.001622),
        (55000, 0.055, True, True, 0.000709),
    ],
)
def test_CDA_control_linkage(Re_l, linkage_length, is_covered, is_top, CDA):
    """Wind-tunnel data by Würz (1989), from `studies/LinkageDrag`."""
    assert CDA_control_linkage(
        Re_l, linkage_length, is_covered=is_covered, is_top=is_top
    ) == pytest.approx(CDA, rel=0.15)


def test_CDA_control_surface_gaps():
    """
    Hoerner, "Fluid Dynamic Drag", 1965, p. 5-13: drag coefficients of 0.5 for side gaps (on gap
    width times wing thickness), and of 0.025 for the hinge gap (on gap width times span).
    """
    assert CDA_control_surface_gaps(
        local_chord=1.0,
        control_surface_span=2.0,
        local_thickness_over_chord=0.12,
        side_gap_width=0.01,
        hinge_gap_width=0.005,
    ) == pytest.approx(2 * 0.5 * 0.01 * 0.12 + 0.025 * 0.005 * 2.0)


def test_CDA_protruding_bolt_or_rivet():
    """Hoerner's drag coefficients on frontal area: 0.32 for a round head, 0.80 for a hex bolt."""
    area = 3.14159265 / 4 * 0.01**2
    for kind, CD in [("round_head_bolt", 0.32), ("hex_bolt", 0.80)]:
        assert CDA_protruding_bolt_or_rivet(0.01, kind) == pytest.approx(CD * area)
    with pytest.raises(ValueError):
        CDA_protruding_bolt_or_rivet(0.01, "nail")


if __name__ == "__main__":
    pytest.main([__file__])
