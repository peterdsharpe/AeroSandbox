"""
A symmetric airfoil gives no lift and no moment at zero angle of attack, in every library. At opposite angles and flap
deflections, lift and moment are opposite, drag the same, and the upper and lower sides swap.

The tolerance is rounding: 32 eps times the lift, as in `test_aero_3D/test_symmetric_airplanes.py`. The Kulfan weights of the NACA
0012 are symmetric to rounding, too.
"""

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_2D.airfoil_polar_functions import (
    airfoil_coefficients_post_stall,
)

ROUNDING = 32 * onp.finfo(float).eps
# Angle of attack [deg] and flap deflection [deg]: zero, then pairs of opposite ones
STATES = onp.array([[0, 0], [4, 0], [-4, 0], [2, 6], [-2, -6], [100, 0], [-100, 0]])


def neuralfoil(airfoil):
    def f(states):
        rows = []
        for i in range(len(STATES)):
            aero = airfoil.get_aero_from_neuralfoil(
                alpha_deg=states[i, 0],
                Re=3e5,
                mach=0.6,  # With the transonic part
                control_surfaces=[asb.ControlSurface(deflection_deg=states[i, 1])],
            )
            rows.append(
                np.stack(
                    [
                        np.reshape(aero[k], ())
                        for k in ("CL", "CM", "CD", "Cpmin", "Top_Xtr", "Bot_Xtr")
                    ]
                )
            )
        return np.stack(rows, axis=1)

    return f


def post_stall(states):
    """The model has no flaps: these rows are the same as plain ones."""
    CL, CD, CM = airfoil_coefficients_post_stall(
        asb.Airfoil("naca0012"), alpha_deg=states[:, 0]
    )
    return np.stack([CL, CM, CD])


@pytest.mark.parametrize(
    "f",
    [
        neuralfoil(asb.KulfanAirfoil("naca0012")),
        neuralfoil(asb.Airfoil("naca0012")),
        post_stall,
    ],
    ids=["KulfanAirfoil", "Airfoil", "airfoil_coefficients_post_stall"],
)
def test_symmetric_airfoil(f, in_library):
    results = in_library(f, STATES)
    (CL, CM), even = results[:2], results[2:4]
    scale = onp.max(onp.abs(CL))
    assert [CL[0], CM[0]] == pytest.approx([0, 0], abs=ROUNDING * scale)
    for plus, minus in [(1, 2), (3, 4), (5, 6)]:
        assert abs(CL[plus]) > 1e6 * ROUNDING * scale  # Far from rounding
        assert results[:2, minus] == pytest.approx(
            -results[:2, plus], rel=0, abs=ROUNDING * scale
        )
        assert even[:, minus] == pytest.approx(
            even[:, plus], rel=ROUNDING, abs=ROUNDING * scale
        )
        if len(results) > 4:  # The transition points of the upper and lower sides swap
            assert results[4:, minus] == pytest.approx(
                results[5:3:-1, plus], rel=ROUNDING
            )
