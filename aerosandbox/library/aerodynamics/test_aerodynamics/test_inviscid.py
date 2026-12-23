import aerosandbox.numpy as np
import pytest

from aerosandbox.library.aerodynamics.inviscid import (
    _relative_aspect_ratios_of_a_vee,
    oswalds_efficiency,
)


def test_oswalds_efficiency_valid_methods():
    for method in ["nita_scholz", "kroo"]:
        e = oswalds_efficiency(
            taper_ratio=0.5,
            aspect_ratio=8,
            sweep=10,
            method=method,
        )
        assert 0 < e <= 1


def test_oswalds_efficiency_invalid_method_raises_value_error():
    """Used to raise UnboundLocalError instead of ValueError."""
    with pytest.raises(ValueError):
        oswalds_efficiency(
            taper_ratio=0.5,
            aspect_ratio=8,
            method="raymer",
        )


def solve_crossflow_around_a_vee(dihedral, gap, is_equal, n=100):
    """
    Compute the apparent mass of a V in the Trefftz plane, for motion of each half along its normal.

    This is relative to that of a flat plate with the same length. It uses `n` panels with a constant doublet strength
    on each half, which has a length of 1.
    """
    distance = (1 - np.cos(np.linspace(0, np.pi, n + 1))) / 2
    along = np.array([np.cosd(dihedral), np.sind(dihedral)])
    normal = np.array([-along[1], along[0]])
    ends = [gap / 2, 0] + distance[:, None] * along
    centers = (ends[1:] + ends[:-1]) / 2

    def normal_velocities(vortices):
        delta = centers[:, None] - vortices[None]
        velocity = np.stack([-delta[..., 1], delta[..., 0]], axis=-1)
        return velocity @ normal / (2 * np.pi * np.sum(delta**2, axis=-1))

    right = normal_velocities(ends)
    left = normal_velocities(ends * [-1, 1]) * (-1 if is_equal else 1)
    influence = -np.diff(right + left, axis=1)
    strengths = np.linalg.solve(influence, np.ones(n))
    return 2 * np.sum(strengths * np.diff(distance)) / np.pi


@pytest.mark.parametrize(
    "dihedral, gap", [(0, 0), (5, 0), (35, 0), (60, 0), (80, 0), (90, 0.3), (90, 2)]
)
def test_relative_aspect_ratios_of_a_vee(dihedral, gap):
    """Compares this with a numerical solution of the flow, which is about 0.6% too high for a flat plate."""
    relative_aspect_ratios = _relative_aspect_ratios_of_a_vee(
        cos_squared_dihedral=np.cosd(dihedral) ** 2, gap=gap
    )
    flow = [
        solve_crossflow_around_a_vee(dihedral, gap, is_equal)
        for is_equal in (True, False)
    ]
    # The effect of a gap is approximate, within 7% here.
    assert relative_aspect_ratios == pytest.approx(flow, rel=0.08 if gap else 0.015)


def test_limits_of_relative_aspect_ratios_of_a_vee():
    assert _relative_aspect_ratios_of_a_vee(1) == pytest.approx(
        (1, 4 / np.pi**2), rel=1e-5
    )
    assert _relative_aspect_ratios_of_a_vee(0)[1] == pytest.approx(1 / 4, rel=0.01)
    # Two fins that are far apart are two wings, each with half of the total aspect ratio
    assert _relative_aspect_ratios_of_a_vee(0, gap=100) == pytest.approx(
        (1 / 2, 1 / 2), rel=1e-3
    )


if __name__ == "__main__":
    pytest.main([__file__])
