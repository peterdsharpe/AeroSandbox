from aerosandbox._renamed import renamed_arguments
from aerosandbox.geometry import Airfoil
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Vectorizable


@renamed_arguments
def airfoil_coefficients_post_stall(
    airfoil: Airfoil,
    *,
    alpha_deg: Vectorizable,
):
    """
    Estimate post-stall aerodynamics of an airfoil.

    Uses methods given in [1]_, with the coefficients that it gives for the NACA 0012: the airfoil's shape is not used
    yet, so every airfoil gets the numbers of the NACA 0012, and the moment coefficient is 0. These numbers may improve in
    a 5.x release.

    Parameters
    ----------
    airfoil : Airfoil
        The airfoil to analyze. Should be an AeroSandbox Airfoil object. Not used yet: see above.
    alpha_deg : Vectorizable
        The angle of attack [degrees]. Can be either a float or an array of floats.

    Returns
    -------
    tuple
        A tuple of (CL, CD, CM), the lift, drag, and moment coefficients. Each has the same
        shape as `alpha_deg`. CM is 0.

    References
    ----------
    .. [1] Truong, V. K. "An analytical model for airfoil aerodynamic characteristics over
       the entire 360deg angle of attack range". J. Renewable Sustainable Energy. 2020.
       doi: 10.1063/1.5126055
    """
    sina = np.sind(alpha_deg)
    cosa = np.cosd(alpha_deg)

    ##### Normal force calulation
    # Cd90_fp = aerolib.Cd_flat_plate_normal() # TODO implement
    # Cd90_0 = Cd90_fp - 0.83 * airfoil.LE_radius() - 1.46 / 2 * airfoil.max_thickness() + 1.46 * airfoil.max_camber()
    # Cd270_0 = Cd90_fp - 0.83 * airfoil.LE_radius() - 1.46 / 2 * airfoil.max_thickness() - 1.46 * airfoil.max_camber()

    ### Values for NACA0012
    Cd90_0 = 2.08
    pn2_star = 8.36e-2
    pn3_star = 4.06e-1
    pt1_star = 9.00e-2
    pt2_star = -1.78e-1
    pt3_star = -2.98e-1

    Cd90 = Cd90_0 + pn2_star * cosa + pn3_star * cosa**2
    CN = Cd90 * sina

    ##### Tangential force calculation
    CT = (pt1_star + pt2_star * cosa + pt3_star * cosa**3) * sina**2

    ##### Conversion to wind axes
    CL = CN * cosa + CT * sina
    CD = CN * sina - CT * cosa
    CM = np.zeros_like(CL)  # TODO

    return CL, CD, CM


if __name__ == "__main__":
    af = Airfoil("naca0012")
    alpha_deg = np.linspace(0, 360, 721)
    CL, CD, CM = airfoil_coefficients_post_stall(af, alpha_deg=alpha_deg)
    from aerosandbox.tools.pretty_plots import plt, show_plot, set_ticks

    fig, ax = plt.subplots(1, 2, figsize=(8, 5))
    plt.sca(ax[0])
    plt.plot(alpha_deg, CL)
    plt.xlabel("AoA")
    plt.ylabel("CL")
    set_ticks(45, 15, 0.5, 0.1)
    plt.sca(ax[1])
    plt.plot(alpha_deg, CD)
    plt.xlabel("AoA")
    plt.ylabel("CD")
    set_ticks(45, 15, 0.5, 0.1)
    show_plot()
