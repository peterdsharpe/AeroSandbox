import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


def test_find_angles_of_attack():
    """
    Find the angles of attack of a NACA 0012 for several lift coefficients at once. The airfoil is symmetric, and
    its lift slope is close to the 2 pi per radian, or 0.11 per degree, of thin-airfoil theory.
    """
    CL = np.linspace(-0.5, 0.5, 5)
    opti = asb.Opti()
    alpha = opti.variable(init_guess=5, n_vars=5, lower_bound=-30, upper_bound=30)
    aero = asb.Airfoil("naca0012").get_aero_from_neuralfoil(
        alpha_deg=alpha, Re=1e6, mach=0
    )
    opti.subject_to(aero["CL"] == CL)
    sol = opti.solve(verbose=False)

    assert sol(aero["CL"]) == pytest.approx(CL)
    assert sol(alpha) == pytest.approx(CL / 0.11, abs=0.15)
    assert sol(alpha) == pytest.approx(-sol(alpha)[::-1], abs=1e-3)
