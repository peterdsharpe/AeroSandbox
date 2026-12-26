import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_2D.airfoil_polar_functions import (
    airfoil_coefficients_post_stall,
)


def test_post_stall_model():
    """
    The model of Truong, "An analytical model for airfoil aerodynamic characteristics over the entire 360deg
    angle of attack range", 2020, for a NACA 0012. It knows no airfoil shape, so a symmetric one must come out.
    """
    alpha = np.array([0, 45, 90, 135, 180])
    airfoil = asb.Airfoil("naca0012")
    CL, CD, CM = airfoil_coefficients_post_stall(airfoil, alpha_deg=alpha)
    CL_down, CD_down, _ = airfoil_coefficients_post_stall(airfoil, alpha_deg=-alpha)

    # Like a flat plate: no lift at 90 degrees, but a drag coefficient of about 2
    assert CD[2] == pytest.approx(2.08)
    # The tangential force, towards the leading edge
    assert CL[2] == pytest.approx(0.09)
    # Along the flow in either direction, there is neither, since the model leaves friction out
    assert CL[[0, 4]] == pytest.approx(0, abs=1e-9)
    assert CD[[0, 4]] == pytest.approx(0, abs=1e-9)

    # Values of version 4.3
    assert CL[[1, 3]] == pytest.approx([1.1211, -0.9984], abs=1e-4)
    assert CD[[1, 3]] == pytest.approx([1.2210, 1.2255], abs=1e-4)

    assert CD_down == pytest.approx(CD)
    assert CL_down == pytest.approx(-CL)
    assert CM.shape == alpha.shape
