import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Vectorizable


def critical_mach(fineness_ratio_nose: Vectorizable) -> Vectorizable:
    """
    Return the transonic critical Mach number for a streamlined fuselage.

    Fitted to data from Raymer "Aircraft Design: A Conceptual Approach" 2nd Ed., Fig. 12.28.
    See figure + study + fit in: /studies/FuselageCriticalMach/

    Parameters
    ----------
    fineness_ratio_nose : Vectorizable
        The fineness ratio of the nose section of the fuselage.

        Specifically, fineness_ratio_nose = L_n / d, where:

        * L_n is the length from the nose to the longitudinal location at which the fuselage
          cross section becomes essentially constant, and:

        * d is the body diameter at that location.

        (The factor of 2 relative to the x-axis of Raymer Fig. 12.28, which plots against
        2 * L_n / d, is applied internally.)

    Returns
    -------
    Vectorizable
        The critical Mach number.
    """
    p = {"a": 11.087202397070559, "b": 13.469755774708842, "c": 4.034476257077558}

    mach_dd = 1 - (p["a"] / (2 * fineness_ratio_nose + p["b"])) ** p["c"]

    ### The following approximate relation is derived in W.H. Mason, "Configuration Aerodynamics", Chapter 7. Transonic Aerodynamics of Airfoils and Wings.
    ### Equation 7-8 on Page 7-19.
    ### This is in turn based on Lock's proposed empirically-derived shape of the drag rise, from Hilton, W.F., High Speed Aerodynamics, Longmans, Green & Co., London, 1952, pp. 47-49
    mach_crit = mach_dd - (0.1 / 80) ** (1 / 3)

    return mach_crit


def jorgensen_eta(fineness_ratio: Vectorizable) -> Vectorizable:
    """
    Estimate the eta parameter (crossflow lift multiplier) of a fuselage.

    A fit for the eta parameter, as described in:

    Jorgensen, Leland Howard. "Prediction of Static Aerodynamic Characteristics for Slender Bodies
    Alone and with Lifting Surfaces to Very High Angles of Attack". NASA TR R-474. 1977.

    Fits performed in /studies/FuselageJorgensenEtaFitting/

    Parameters
    ----------
    fineness_ratio : Vectorizable
        The fineness ratio of the fuselage. (length / diameter)

    Returns
    -------
    Vectorizable
        An estimate of eta.
    """
    x = fineness_ratio
    p = {
        "1scl": 23.009059965179222,
        "1cen": -122.76900250914575,
        "2scl": 13.006453125841258,
        "2cen": -24.367562906887436,
    }
    return 1 - p["1scl"] / (x - p["1cen"]) - (p["2scl"] / (x - p["2cen"])) ** 2


def fuselage_base_drag_coefficient(mach: Vectorizable) -> Vectorizable:
    """
    Estimate the base drag coefficient of a cylindrical fuselage.

    A fit for the fuselage base drag coefficient, as described in:

    MIL-HDBK-762: DESIGN OF AERODYNAMICALLY STABILIZED FREE ROCKETS:
        * Section 5-5.3.1 Body-of-Revolution Base Drag, Rocket Jet Plume-Off
        * Figure 5-140: Effects of Mach Number and Reynolds Number on Base Pressure

    Fits in /studies/FuselageBaseDragCoefficient

    Parameters
    ----------
    mach : Vectorizable
        Mach number [-].

    Returns
    -------
    Vectorizable
        Fuselage base drag coefficient.
    """

    m = mach
    p = {
        "a": 0.18024110740341143,
        "center_sup": -0.21737019935624047,
        "m_trans": 0.9985447737532848,
        "pc_sub": 0.15922582283573747,
        "pc_sup": 0.04698820458826384,
        "scale_sup": 0.34978926411193456,
        "trans_str": 9.999987483414937,
    }

    return np.blend(
        p["trans_str"] * (m - p["m_trans"]),
        p["pc_sup"] + p["a"] * np.exp(-((p["scale_sup"] * (m - p["center_sup"])) ** 2)),
        p["pc_sub"],
    )


def fuselage_form_factor(
    fineness_ratio: Vectorizable, ratio_of_corner_radius_to_body_width: Vectorizable = 0.5
):
    """
    Compute the form factor of a fuselage as a function of various geometrical parameters.

    Assumes the body cross section is a rounded square with constant-radius-of-curvature fillets.
    Body cross section can therefore vary from a true square to a true circle.

    Uses the methodology described in:

    Götten, Falk; Havermann, Marc; Braun, Carsten; Marino, Matthew; Bil, Cees.
    "Improved Form Factor for Drag Estimation of Fuselages with Various Cross Sections.
    AIAA Journal of Aircraft, 2021. DOI: 10.2514/1.C036032

    https://arc.aiaa.org/doi/10.2514/1.C036032

    Assumes fully turbulent flow. Coefficient of determination found in the paper above was 0.95.

    Note: the value returned does not account for any base separation (other than minor
    aft-closure separation). The equations were also fit to relatively-shape-optimized fuselages,
    and will be overly-optimistic for unoptimized shapes.

    Parameters
    ----------
    fineness_ratio : Vectorizable
        The fineness ratio of the body (length / diameter).
    ratio_of_corner_radius_to_body_width : Vectorizable
        A parameter that describes the cross-sectional shape of the fuselage. Precisely, this is
        the ratio of corner radius to body width.

        * A value of 0 corresponds to a true square.

        * A value of 0.5 (default) corresponds to a true circle.

    Returns
    -------
    form_factor
        The form factor of the body, defined as:

        C_D = C_f * form_factor * (S_wet / S_ref)
    """
    fr = fineness_ratio
    r = 2 * ratio_of_corner_radius_to_body_width

    cs1 = -0.825885 * r**0.411795 + 4.0001
    cs2 = -0.340977 * r**7.54327 - 2.27920
    cs3 = -0.013846 * r**1.34253 + 1.11029

    form_factor = cs1 * fr**cs2 + cs3

    return form_factor


def munk_apparent_mass_factor(fineness_ratio: Vectorizable) -> Vectorizable:
    """
    Compute the factor by which the inviscid loads on a body of finite length are smaller than in slender-body theory.

    This is `k2 - k1`, the difference between the apparent mass coefficients in crossflow and in axial flow. The formula
    is exact for the moment on an ellipsoid of revolution. See Munk, "The Aerodynamic Forces on Airship Hulls", NACA
    Report 184, 1924; and Lamb, "Hydrodynamics", 6th Ed., 1932, Art. 114.

    Parameters
    ----------
    fineness_ratio : Vectorizable
        The length of the body divided by its maximum diameter [-]. Below 1, the body is an oblate spheroid, shorter
        along its axis than across it, whose factor is negative. The factor is analytic in the fineness ratio, also at a
        sphere (1), where it is 0. A fineness ratio of 0 or less counts as a sphere.

    Returns
    -------
    Vectorizable
        The factor [-], from 0 for a sphere to 1 for an infinitely slender body.
    """
    _, alpha_0, beta_0, _ = _spheroid_coefficients(fineness_ratio)
    return beta_0 / (2 - beta_0) - alpha_0 / (2 - alpha_0)


_N_TERMS = 52  # Of the series of `_spheroid_coefficients()` for |x| < 1/2: the first left out is below 2^-52 / 100


def _spheroid_coefficients(fineness_ratio: Vectorizable) -> tuple[Vectorizable, Vectorizable, Vectorizable, Vectorizable]:
    """
    Of a spheroid of this fineness ratio f, its length along its axis over its diameter (prolate above 1, oblate below 1):
    x = 1 - 1 / f^2, the square of the eccentricity of a prolate one; Lamb's alpha_0 and beta_0 (Art. 114), from which its
    added masses follow, k1 = alpha_0 / (2 - alpha_0) along its axis and k2 = beta_0 / (2 - beta_0) across it (Art. 373);
    and (beta_0 - alpha_0) / x. All are analytic in f: with S(x), the sum of x^k / (2 k + 3) over k >= 0, alpha_0 =
    2 (1 - x) S and beta_0 = 1 - (1 - x) S. Near a sphere, where |x| < 1/2, this series gives them to rounding, and beyond
    S = (artanh(s) - s) / s^3 with s = sqrt(x) (prolate; artanh(s) = ln(f (1 + s)), without a difference that loses
    digits for long bodies), or (t - arctan(t)) / t^3 with t = sqrt(-x) (oblate), so that the two join to rounding.
    """
    f = np.where(fineness_ratio > 0, fineness_ratio, 1.0)
    x = 1 - 1 / f**2
    is_near = np.abs(x) < 0.5
    near = np.where(is_near, x, 0.0)  # (Each formula gets inputs where it holds, also where it is not chosen)
    S_near, T_near = 0 * near, 0 * near  # T is the sum of x^k / (2 k + 5): (S - 1/3) / x
    for k in reversed(range(_N_TERMS)):
        S_near, T_near = S_near * near + 1 / (2 * k + 3), T_near * near + 1 / (2 * k + 5)
    is_prolate = x >= 0.5
    s = np.sqrt(np.where(is_prolate, x, 0.75))
    S_prolate = (np.log(np.where(is_prolate, f, 2.0) * (1 + s)) - s) / s**3
    t = np.sqrt(np.where(x <= -0.5, -x, 0.75))
    S_far = np.where(is_prolate, S_prolate, (t - np.arctan(t)) / t**3)
    S = np.where(is_near, S_near, S_far)
    T = np.where(is_near, T_near, (S_far - 1 / 3) / np.where(is_near, 1.0, x))
    return x, 2 * (1 - x) * S, 1 - (1 - x) * S, 3 * (S - T)
