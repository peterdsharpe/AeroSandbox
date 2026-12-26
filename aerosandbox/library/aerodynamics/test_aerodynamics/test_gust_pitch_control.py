import numpy as onp
import pytest

import aerosandbox.numpy as np
from aerosandbox.library.aerodynamics.unsteady import (
    calculate_lift_due_to_pitching_profile,
    calculate_lift_due_to_transverse_gust,
    calculate_reduced_time,
)
from aerosandbox.library.gust_pitch_control import TransverseGustPitchControl


def test_transverse_gust_pitch_control_constructs_and_solves():
    """
    Regression test: TransverseGustPitchControl used to crash on construction
    with a TypeError, because its governing equations called np.sum() on a
    generator expression (which NumPy rejects and which the dual-backend
    asarray() cannot convert).
    """
    N = 15
    time = np.linspace(0, 5, N)
    wing_velocity = 2.0
    chord = 2.0
    reduced_time = calculate_reduced_time(time, wing_velocity, chord)
    gust_profile = 0.1 * np.sin(2 * np.pi * time / 5)  # smooth gust

    optimal = TransverseGustPitchControl(  # crashed before the fix
        reduced_time=reduced_time,
        gust_profile=gust_profile,
        velocity=wing_velocity,
    )

    optimal.calculate_transients()  # also crashed before the fix (same pattern)

    assert onp.all(onp.isfinite(optimal.optimal_pitching_profile_rad))
    assert onp.all(onp.isfinite(optimal.optimal_lift_history))
    assert onp.all(onp.isfinite(optimal.pitching_lift))
    assert onp.all(onp.isfinite(optimal.gust_lift))
    assert onp.all(onp.isfinite(optimal.added_mass_lift))

    # The optimizer should hold the initial angle of attack at zero, per the constraint.
    assert optimal.optimal_pitching_profile_rad[0] == pytest.approx(0, abs=1e-6)


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize("stretching", [1.0, 1.7])
def test_lift_histories_match_unsteady_library(stretching):
    """
    The lift histories agree with the Duhamel integrals of the unsteady library, on even and on
    uneven time steps. On these uneven steps, the gust lift used to be off by 0.40, with a peak
    of 0.71.
    """
    reduced_time = 20 * onp.linspace(0, 1, 61) ** stretching
    velocity = 5.0

    def gust(s):
        return onp.exp(-(((s - 7) / 2) ** 2))

    optimal = TransverseGustPitchControl(reduced_time, gust(reduced_time), velocity)
    optimal.calculate_transients()

    def pitch(s):
        return onp.interp(s, reduced_time, optimal.optimal_pitching_profile_deg)

    for actual, expected in [
        (
            optimal.gust_lift,
            calculate_lift_due_to_transverse_gust(reduced_time, gust, velocity),
        ),
        (
            optimal.pitching_lift,
            calculate_lift_due_to_pitching_profile(
                reduced_time, angle_of_attack_deg=pitch
            ),
        ),
    ]:
        assert actual == pytest.approx(expected[:-1], abs=0.08)

    assert optimal.optimal_lift_history == pytest.approx(
        optimal.gust_lift + optimal.pitching_lift + optimal.added_mass_lift
    )


def test_cancels_a_gust_on_a_fine_grid():
    """
    The optimal maneuver leaves no lift. From an initial guess of 1 radian for all angles of attack,
    the solver did not converge on this grid.
    """
    reduced_time = onp.linspace(0, 20, 120)
    gust_profile = onp.exp(-(((reduced_time - 7) / 2) ** 2))
    optimal = TransverseGustPitchControl(reduced_time, gust_profile, velocity=5.0)
    optimal.calculate_transients()

    assert onp.max(onp.abs(optimal.gust_lift)) > 0.5
    assert optimal.optimal_lift_history == pytest.approx(0, abs=1e-8)


if __name__ == "__main__":
    pytest.main([__file__])
