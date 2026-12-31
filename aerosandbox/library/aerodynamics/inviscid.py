import aerosandbox.numpy as np
from aerosandbox._renamed import renamed_arguments
from typing import Literal

from aerosandbox.numpy.typing import Vectorizable


def induced_drag(
    lift,
    span,
    dynamic_pressure,
    oswalds_efficiency=1,
):
    """
    Compute the induced drag associated with a lifting planar wing.

    Parameters
    ----------
    lift
        Lift force [Newtons]
    span
        Wing span [meters]
    dynamic_pressure
        Dynamic pressure [Pascals]
    oswalds_efficiency
        Oswald's efficiency factor [-]

    Returns
    -------
    Vectorizable
        Induced drag force [Newtons]
    """
    return lift**2 / (dynamic_pressure * np.pi * span**2 * oswalds_efficiency)


def _inviscid_span_efficiency(
    taper_ratio: Vectorizable,
    aspect_ratio: Vectorizable,
    sweep_deg: Vectorizable = 0.0,
) -> Vectorizable:
    """
    Compute the inviscid span efficiency of a planar, tapered, swept, untwisted wing [-].

    This is `e_theo` of Nita and Scholz (Eq. 36 and 37; see `oswalds_efficiency()`): the span efficiency from
    lifting-line theory. It leaves out their factor `k_e_D0`, which accounts for the growth of the viscous drag with
    lift. Use it when the profile drag is computed at the actual lift coefficient, as with NeuralFoil or XFoil.

    Against a converged vortex-lattice method, for planar wings with a straight quarter-chord line at aspect ratios of 4
    to 12 and taper ratios of 0.2 to 1, this is 0.2 to 3.8% low without sweep, up to 4.1% low with sweeps back to 30
    degrees, and from 5.2% low to 0.4% high with sweeps forward to -20 degrees. For forward sweep, see
    `optimal_taper_ratio()`: at -30 to -40 degrees, which the fit does not cover, this is from 4.2% low to 5.5% high.
    """

    def f(
        taper,
    ):  # f(lambda), given as Eq. 36 in the Nita and Scholz paper.
        return (
            0.0524 * taper**4
            - 0.15 * taper**3
            + 0.1659 * taper**2
            - 0.0706 * taper
            + 0.0119
        )

    delta_lambda = -0.357 + optimal_taper_ratio(sweep_deg=sweep_deg)
    # Eq. 37 in Nita & Scholz.
    # Note: there is a typo in the cited paper; the negative in the exponent was omitted.
    # A bit of thinking about this reveals that this omission must be erroneous.

    # The polynomial is a fit for taper ratios up to 1, and grows far too fast above. There, continue it with its slope at
    # 1, as a function of the inverse taper ratio (root_chord / tip_chord), which cannot get below 0.
    x = 1 - delta_lambda
    slope = 4 * 0.0524 * x**3 - 3 * 0.15 * x**2 + 2 * 0.1659 * x - 0.0706
    excess = np.maximum(taper_ratio - 1, 0)
    loss = f(taper_ratio - excess - delta_lambda) + slope * excess / (1 + excess)

    return 1 / (1 + loss * aspect_ratio)


def _relative_aspect_ratios_of_a_vee(
    cos_squared_dihedral: Vectorizable,
    gap: Vectorizable = 0.0,
) -> tuple[float, float]:
    """
    Compute the effective aspect ratio of a symmetric wing with dihedral, relative to its geometric aspect ratio.

    The effective aspect ratio is that of the flat wing, without a gap, that has the same lift slope and induced drag for
    the loads normal to its surface. It differs between loads that are equal on both halves of the wing, such as lift, and
    loads that are opposite, such as those due to sideslip or roll rate. The geometric aspect ratio is span^2 / area, both
    measured along the surface.

    If the halves touch, this follows from the exact flow in the Trefftz plane. The function::

        f(z) = C * (z - 1)^(1 - g) * (z + 1)^(1 + g) / z,   with g = dihedral / 90 deg

    maps the outside of the unit circle to the outside of a V, whose halves have the length `2 * C * h`, with
    `h^2 = (1 - g)^(1 - g) * (1 + g)^(1 + g)`. At large z, `f(z) = C * (z + 2 * g + (2 * g^2 - 1) / z + ...)`, so that the
    apparent masses for vertical and for sideways motion of a V with halves of length `s` are::

        pi * density * s^2 * (1 - g^2) / h^2   and   pi * density * s^2 * g^2 / h^2

    That of a flat wing is `pi * density * s^2`. For slender wings, these give the lift (R. T. Jones, "Properties of
    Low-Aspect-Ratio Pointed Wings at Speeds Below and Above the Speed of Sound", NACA Report 835, 1946), and for all wings
    the smallest induced drag. For the relation between apparent mass and mapping function, see Nielsen, "Missile
    Aerodynamics", 1960, Ch. 10.

    If the halves are far apart, each is a wing by itself, with half the aspect ratio. In between, the influence between
    the halves fades as that between the wings of a biplane (Prandtl, "Induced Drag of Multiplanes", NACA TN 182, 1924).
    The gap of a flat wing has no effect here, since usually a fuselage fills it.

    Parameters
    ----------
    cos_squared_dihedral : Vectorizable
        The square of the cosine of the dihedral angle [-]. For a wing with a dihedral that varies over the span, the mean.
    gap : Vectorizable
        The distance between the roots of the two halves, divided by the length of a half [-].

    Returns
    -------
    tuple[float, float]
        The relative aspect ratios for equal loads (1 for a flat wing, infinite for two fins that coincide), and for
        opposite loads (4 / pi^2 for a flat wing, 1/4 for two fins that coincide).
    """
    # The added number avoids 0 / 0 at 0 and 90 degrees of dihedral, and smooths a cusp at 90 degrees.
    cos = (cos_squared_dihedral + 1e-6) ** 0.5
    sin = (1 - cos_squared_dihedral + 1e-6) ** 0.5
    g = np.arctan2(sin, cos) / (np.pi / 2)
    h_squared = (1 - g) ** (1 - g) * (1 + g) ** (1 + g)

    # The influence between the wings of a biplane with this gap, as a fraction of that without a gap. This agrees with
    # Prandtl's result for elliptic loads within 0.04, and tends to 1 / (8 * G^2) for large gaps G, as it does.
    G = gap * sin**2
    influence = 1 / (1 + 4 * G + 8 * G**2)

    return tuple(
        1 / (influence * inverse_if_touching + (1 - influence) * 2)
        for inverse_if_touching in (
            h_squared * cos**2 / (1 - g**2),
            h_squared * sin**2 / g**2,
        )
    )


@renamed_arguments
def oswalds_efficiency(
    taper_ratio: Vectorizable,
    aspect_ratio: Vectorizable,
    *,
    sweep_deg: Vectorizable = 0.0,
    fuselage_diameter_to_span_ratio: Vectorizable = 0.0,
    method: Literal["nita_scholz", "kroo"] = "nita_scholz",
    CD0: Vectorizable = 0.02,
) -> Vectorizable:
    """
    Compute the Oswald's efficiency factor for a planar, tapered, swept wing.

    Based on "Estimating the Oswald Factor from Basic Aircraft Geometrical Parameters"
    by M. Nita, D. Scholz; Hamburg Univ. of Applied Sciences, 2012.
    https://www.fzt.haw-hamburg.de/pers/Scholz/OPerA/OPerA_PUB_DLRK_12-09-10.pdf

    Implementation of Section 5 from the above paper.

    The fit is for backwards-swept wings (0 <= sweep_deg < 90); for forward sweep, see `optimal_taper_ratio()`.

    Parameters
    ----------
    taper_ratio : Vectorizable
        Taper ratio of the wing (tip_chord / root_chord) [-]
    aspect_ratio : Vectorizable
        Aspect ratio of the wing (b^2 / S) [-]
    sweep_deg : Vectorizable
        Wing quarter-chord sweep angle [deg]
    fuselage_diameter_to_span_ratio : Vectorizable
        Ratio of the fuselage diameter to the wingspan; used for a fuselage-interference
        correction factor [-]
    method : Literal["nita_scholz", "kroo"]
        The estimation method to use. One of "nita_scholz" (default) or "kroo".
    CD0 : Vectorizable
        Zero-lift drag coefficient of the airplane [-]. Only the "kroo" method uses this, to
        estimate the viscous part of the lift-dependent drag. The default of 0.02 is typical of
        jet transports.

    Returns
    -------
    Vectorizable
        Oswald's efficiency factor [-]
    """
    e_theo = _inviscid_span_efficiency(taper_ratio, aspect_ratio, sweep_deg)

    ### Correction factors, with nomenclature from Nita & Scholz
    k_e_F = 1 - 2 * (fuselage_diameter_to_span_ratio) ** 2
    k_e_D0 = np.mean(
        [
            0.873,  # jet transport
            0.864,  # business jet
            0.804,  # turboprop
            0.804,  # general aviation
        ]
    )
    k_e_M = 1
    # Compressibility correction not added because it only becomes significant well after M_crit, after which wave
    # drag dominates. Nita & Scholz also do not provide a model that extrapolates sensibly beyond M=0.9 or so,
    # so value is limited.

    if method == "nita_scholz":
        e = e_theo * k_e_F * k_e_D0 * k_e_M
    elif method == "kroo":
        mach_correction_factor = 1
        Q = 1 / (e_theo * k_e_F)
        P = 0.38 * CD0  # Eq. 7 in Nita & Scholz

        e = mach_correction_factor / (Q + P * np.pi * aspect_ratio)

    else:
        raise ValueError(
            f"{method=!r} is not a valid method for oswalds_efficiency(). "
            f"Valid options are: 'nita_scholz', 'kroo'."
        )

    return e


@renamed_arguments
def optimal_taper_ratio(
    *,
    sweep_deg=0.0,
) -> Vectorizable:
    """
    Compute the optimal (minimum-induced-drag) taper ratio for a given quarter-chord sweep angle.

    Based on "Estimating the Oswald Factor from Basic Aircraft Geometrical Parameters"
    by M. Nita, D. Scholz; Hamburg Univ. of Applied Sciences, 2012.

    The fit, 0.45 * exp(-0.0375 * sweep_deg), is for backwards-swept wings (0 <= sweep_deg < 90). For forward sweep, it
    would grow without bound, and the span efficiency with it would fall far below that of the vortex-lattice method
    (to a quarter at -30 degrees). There, with the forward sweep s = -sweep_deg and k = 0.45 * 0.0375, this is
    0.45 + k * s / (1 + k * s / 0.1). It has the fit's value and slope at zero sweep, so that the span efficiency has a
    continuous slope, and it levels off at 0.55.

    The 0.1 is fitted to the span efficiency of a converged vortex-lattice method (`VortexLatticeMethod`, with the
    induced drag from the Trefftz plane) of planar, untwisted wings with a straight quarter-chord line and a NACA 0012
    section, at aspect ratios of 4 to 12, taper ratios of 0.2 to 1, and sweeps of 0 to -20 degrees. There, the span
    efficiency of `_inviscid_span_efficiency()`, relative to its own at zero sweep, is within 1.5% of that of the
    vortex-lattice method (RMS 0.5%; with the sweep clipped to zero, 4.6% and 1.2%), and the span efficiency itself is
    as close as with the clip (RMS 2.1%). Beyond -20 degrees, this is extrapolated: at -40 degrees, it is up to 8.3% too
    high at low taper ratios. Near zero sweep, the span efficiency changes faster with sweep than in the vortex-lattice
    method, 3 to 5 times as fast at a taper ratio of 0.2, since the slope there is that of the fit for backwards-swept
    wings. So trapezoidal wings with a straight leading edge and a taper ratio of 0.3 or less, which are swept forward
    by a few degrees, get a span efficiency up to 5.0% low (with the clip, 3.3%). Only the value and the slope are
    continuous at zero sweep, not the curvature.

    Parameters
    ----------
    sweep_deg
        Wing quarter-chord sweep angle [deg]

    Returns
    -------
    Vectorizable
        Optimal taper ratio
    """
    is_forward = sweep_deg < 0
    # Each branch gets only the sweeps that it takes, so that the other one cannot overflow
    forward, aft = (
        np.where(is_forward, -sweep_deg, 0),
        np.where(is_forward, 0, sweep_deg),
    )
    rise = 0.45 * 0.0375 * forward  # The fit continued with its slope at zero sweep
    return np.where(
        is_forward,
        0.45 + rise / (1 + rise / 0.1),
        0.45 * np.exp(-0.0375 * aft),
    )  # Same value and slope at zero


@renamed_arguments
def CL_over_Cl(
    aspect_ratio: Vectorizable,
    mach: Vectorizable = 0.0,
    *,
    sweep_deg: Vectorizable = 0.0,
    Cl_is_compressible: bool = True,
    eta: Vectorizable = 1.0,
) -> Vectorizable:
    """
    Compute the ratio of 3D lift coefficient (with compressibility) to the 2D lift coefficient.

    Specifically: CL_3D / CL_2D. So `2 * pi * CL_over_Cl(aspect_ratio)` is the lift slope of a
    wing [1/rad] at Mach 0 without sweep, as from Helmbold's equation (to within 0.02%, for
    aspect ratios from 2 to 20).

    Parameters
    ----------
    aspect_ratio : Vectorizable
        The aspect ratio of the wing.
    mach : Vectorizable
        The freestream Mach number.
    sweep_deg : Vectorizable
        The sweep of the wing, in degrees. To be most accurate, this should be the sweep at the
        locus of thickest points along the wing.
    Cl_is_compressible : bool
        This flag indicates whether the 2D airfoil data already has compressibility effects
        modeled.

        For example:

        * If this flag is True, this function returns: CL_3D / CL_2D, where CL_2D is the
          sectional lift coefficient based on the local profile at the freestream mach number.

        * If this flag is False, this function returns: CL_3D / CL_2D_at_mach_zero, where
          CL_2D_... is the sectional lift coefficient based on the local profile at mach zero.

        For most accurate results, set this flag to True, and then model profile
        characteristics separately.
    eta : Vectorizable
        The lift slope of the airfoil as a fraction of thin-airfoil theory's 2 pi (DATCOM's kappa, or eta). A
        steeper airfoil loses more of its lift to the downwash, so the ratio falls as this rises.

    Returns
    -------
    Vectorizable
        The ratio CL_3D / CL_2D.
    """
    prandtl_glauert_beta_squared_ideal = 1 - mach**2

    # beta_squared = 1 - mach ** 2
    beta_squared = np.softmax(
        prandtl_glauert_beta_squared_ideal,
        -prandtl_glauert_beta_squared_ideal,
        hardness=3.0,
    )

    ### Alternate formulations
    # CL_ratio = aspect_ratio / (aspect_ratio + 2) # Equivalent to equation in Drela's FVA in incompressible, 2*pi*alpha limit.
    # CL_ratio = aspect_ratio / (2 + np.sqrt(4 + aspect_ratio ** 2))  # more theoretically sound at low aspect_ratio

    ### Formulation from Raymer, Sect. 12.4.1; citing DATCOM.
    # Comparison to experiment suggests this is the most accurate.
    # Symbolically simplified to remove the PG singularity. Written without a division by eta, which makes it the same
    # function for eta > 0, and finite for any eta: at eta = 0 a factor of sweep and Mach number alone, 1 / sqrt(beta^2 +
    # tan^2(sweep)), times beta with `Cl_is_compressible` (1 unswept at Mach 0), as a section without a lift slope sheds
    # no wake.
    CL_ratio = aspect_ratio / (
        2 * eta
        + (
            4 * eta**2
            + (aspect_ratio**2 * beta_squared)
            + (np.tand(sweep_deg) * aspect_ratio) ** 2
        )
        ** 0.5
    )

    if Cl_is_compressible:
        CL_ratio = CL_ratio * beta_squared**0.5

    return CL_ratio


def induced_drag_ratio_from_ground_effect(
    h_over_b: Vectorizable,
):
    """
    Compute the ratio of actual to free-flight induced drag experienced by a wing in ground effect.

    Artificially smoothed below around h/b == 0.05 to retain differentiability and practicality.

    Parameters
    ----------
    h_over_b : Vectorizable
        (Height above ground) divided by (wingspan).

    Returns
    -------
    Vectorizable
        Ratio of induced drag in ground effect to induced drag out of ground effect [unitless]

    References
    ----------
    W. F. Phillips, D. F. Hunsaker, "Lifting-Line Predictions for Induced Drag and Lift in
    Ground Effect", Journal of Aircraft, 2013. Using Equation 5 from the paper, which is modified
    from a model from Torenbeek: Torenbeek, E. "Synthesis of Subsonic Airplane Design", 1982.
    """
    h_over_b = np.softmax(h_over_b, 0, hardness=1 / 0.03)
    return 1 - np.exp(-4.01 * h_over_b**0.717)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    fig, ax = plt.subplots()
    machs = np.linspace(0, 2, 500)
    plt.plot(machs, CL_over_Cl(5, machs, sweep_deg=0))
    p.show_plot()
