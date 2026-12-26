import aerosandbox.numpy as np
import warnings

warnings.warn(
    "This file is deprecated and will be removed in the subsequent version of ASB.\n"
    "You can use `asb.Airfoil.get_aero_from_neuralfoil()` instead\n"
    "to get airfoil aerodynamics for any airfoil.",
    DeprecationWarning,
    stacklevel=2,
)


def default_CL_function(alpha, Re, mach=0, deflection=0):
    """
    Compute the lift coefficient.
    """
    Cl_inc = np.pi * np.sind(2 * alpha)
    return Cl_inc / np.fabs(1 - mach**2) ** 0.5  # Prandtl-Glauert


def default_CD_function(alpha, Re, mach=0, deflection=0):
    """
    Compute the drag coefficient.
    """
    from aerosandbox.library.aerodynamics.viscous import Cf_flat_plate

    Cf = Cf_flat_plate(Re_L=Re, method="hybrid-sharpe-convex")

    ### Form factor model from Raymer, "Aircraft Design". Section 12.5, Eq. 12.30
    t_over_c = 0.12
    FF = 1 + 2 * t_over_c * 100 * t_over_c**4

    return 2 * Cf * FF * (1 + (np.sind(alpha) * 180 / np.pi / 5) ** 2)


def default_CM_function(alpha, Re, mach=0, deflection=0):
    """
    Compute the pitching moment coefficient, as measured about the quarter-chord.
    """
    return np.zeros_like(alpha)
