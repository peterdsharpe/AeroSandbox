from typing import Any
import pytest

import aerosandbox.numpy as np
from aerosandbox.library.aerodynamics.components import (
    CDA_control_linkage,
    CDA_control_surface_gaps,
    CDA_perpendicular_sheet_metal_joint,
    CDA_protruding_bolt_or_rivet,
)


def test_sheet_metal_joints():
    """
    Each `kind` in the docstring is accepted. ("lap_joint_forward_facing_step_with_rounded_bevel" used to raise an
    error, because of a typo.) The drag coefficients, on the frontal area of the sheet, are those of version 4.3.
    """
    for kind, CD in {
        "butt_joint_with_inside_joiner": 0.01,
        "butt_joint_with_inside_weld": 0.01,
        "butt_joint_with_outside_joiner": 0.70,
        "butt_joint_with_outside_weld": 0.51,
        "lap_joint_forward_facing_step": 0.40,
        "lap_joint_backward_facing_step": 0.22,
        "lap_joint_forward_facing_step_with_bevel": 0.11,
        "lap_joint_backward_facing_step_with_bevel": 0.24,
        "lap_joint_forward_facing_step_with_rounded_bevel": 0.04,
        "lap_joint_backward_facing_step_with_rounded_bevel": 0.16,
        "flush_lap_joint_forward_facing_step": 0.13,
        "flush_lap_joint_backward_facing_step": 0.07,
    }.items():
        CDA = CDA_perpendicular_sheet_metal_joint(
            joint_width=2.0, sheet_metal_thickness=0.001, kind=kind
        )
        assert CDA == pytest.approx(CD * 2.0 * 0.001), kind

    with pytest.raises(ValueError, match="kind"):
        CDA_perpendicular_sheet_metal_joint(1.0, 0.001, kind="not_a_joint")  # ty: ignore[invalid-argument-type]  # Not a kind, on purpose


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


def test_CDA_control_linkage_stays_the_same():
    """Values of version 4.3."""
    is_covered = np.array([False, False, True, True])
    is_top = np.array([False, True, False, True])
    assert CDA_control_linkage(1e5, 0.055, is_covered, is_top) == pytest.approx(
        [5.363471e-4, 5.974393e-4, 4.033718e-4, 4.493175e-4], rel=1e-6
    )


def test_CDA_control_surface_gaps():
    """
    Hoerner, "Fluid Dynamic Drag", 1965, p. 5-13: drag coefficients of 0.5 for side gaps (on gap
    width times wing thickness), and of 0.025 for the hinge gap (on gap width times span).
    """
    kwargs: dict[str, Any] = {
        "local_chord": 0.5,
        "control_surface_span": 2.0,
        "local_thickness_over_chord": 0.12,
        "side_gap_width": 0.01,
        "hinge_gap_width": 0.005,
    }
    side_gap = 0.5 * 0.01 * 0.12 * 0.5
    hinge_gap = 0.025 * 0.005 * 2.0
    assert CDA_control_surface_gaps(**kwargs) == pytest.approx(2 * side_gap + hinge_gap)
    assert CDA_control_surface_gaps(**kwargs, n_side_gaps=1) == pytest.approx(
        side_gap + hinge_gap
    )

    # By default, the side gaps are about the largest of 2 mm, 0.6% of the chord and 1% of the span wide, but smoothly
    # (their 100-norm, with no kink where two of them cross), and the hinge gap 3% of the chord
    del kwargs["side_gap_width"], kwargs["hinge_gap_width"]
    side_gap_width = (0.002**100 + 0.003**100 + 0.02**100) ** 0.01
    assert side_gap_width == pytest.approx(0.02, rel=1e-12)
    assert CDA_control_surface_gaps(**kwargs) == pytest.approx(
        CDA_control_surface_gaps(
            **kwargs, side_gap_width=side_gap_width, hinge_gap_width=0.015
        )
    )

    def get_drag_area(span):
        return CDA_control_surface_gaps(0.5, span, 0.12)

    span, step = 0.3, 1e-6  # Where 1% of the span is 0.6% of the chord
    slopes = [
        (get_drag_area(span + sign * step) - get_drag_area(span)) / (sign * step)
        for sign in (-1, 1)
    ]
    assert slopes[0] == pytest.approx(slopes[1], rel=1e-4)


def test_CDA_protruding_bolt_or_rivet():
    """Drag coefficients on the area of the circle, after Hoerner. Values of version 4.3."""
    area = 3.14159265 / 4 * 0.01**2
    for kind, CD in {
        "flush_rivet": 0.002,
        "round_rivet": 0.04,
        "flat_head_bolt": 0.02,
        "round_head_bolt": 0.32,
        "cylindrical_bolt": 0.42,
        "hex_bolt": 0.80,
    }.items():
        assert CDA_protruding_bolt_or_rivet(0.01, kind) == pytest.approx(CD * area)
    with pytest.raises(ValueError):
        CDA_protruding_bolt_or_rivet(0.01, "nail")  # ty: ignore[invalid-argument-type]  # Not a kind, on purpose
