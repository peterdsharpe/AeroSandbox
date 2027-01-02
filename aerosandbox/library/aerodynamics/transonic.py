import aerosandbox.numpy as np
from aerosandbox._renamed import old_argument_names, renamed_arguments
from aerosandbox.numpy.typing import Array, Vectorizable
from aerosandbox.modeling.splines.hermite import (
    cubic_hermite_patch,
)


def sears_haack_drag(radius_max: Vectorizable, length: Vectorizable) -> Vectorizable:
    """
    Compute the idealized drag area (denoted CDA, or equivalently, D/q) of a Sears-Haack body.

    Assumes linearized supersonic (Prandtl-Glauert) flow, and a slender body: use it for fineness
    ratios (length / diameter) of about 5 and more. For short bodies, such as engine nacelles, it is
    far too high: 2.8 times the frontal area at a fineness ratio of 2. Also, the air that flows
    through a nacelle does not have to flow around it.

    https://en.wikipedia.org/wiki/Sears%E2%80%93Haack_body

    Note that drag coefficient and drag area are independent of Mach number for this case
    (assuming linearized supersonic aero).

    Parameters
    ----------
    radius_max : Vectorizable
        The maximum radius of the Sears-Haack body [m].
    length : Vectorizable
        The length of the Sears-Haack body [m].

    Returns
    -------
    Vectorizable
        The drag area (CDA, or D/q) of the body [m^2]. To get the drag force, multiply by the
        dynamic pressure.
    """
    CDA = 9 * np.pi**3 * radius_max**4 / (2 * length**2)
    return CDA


def sears_haack_drag_from_volume(volume: Vectorizable, length: Vectorizable) -> Vectorizable:
    """
    Compute the idealized drag area of a Sears-Haack body, given its volume.

    See the documentation of `sears_haack_drag()`.

    Identical, except takes volume as an input rather than max radius.

    Also returns a drag area (denoted CDA, or equivalently, D/q).

    Parameters
    ----------
    volume : Vectorizable
        The volume of the Sears-Haack body.
    length : Vectorizable
        The length of the Sears-Haack body.

    Returns
    -------
    Vectorizable
        The drag area (CDA, or D/q) of the body.
    """
    CDA = 128 * volume**2 / (np.pi * length**4)
    return CDA


def wave_drag_area_from_series(coefficients: Array) -> Array:
    """
    Compute the zero-lift wave drag area (D/q) of a slender body from the sine series of its area distribution.

    With the body on X0 <= X <= X0 + L, and X = X0 + (L / 2) * (1 - cos(phi)), the slope of its area distribution is
    dS/dX = sum over n of A_n * sin(n * phi). Then, in linearized supersonic (and transonic) flow, the wave drag of the
    body is D/q = (pi / 4) * sum over n of n * A_n^2 (Eminton, ARC R&M 3341, 1963, eq. 10). A Sears-Haack body has
    only A_2 = 3 * S_max / L. Truncating the series gives a lower bound, which grows with the number of terms.

    `ClosedSurface.wave_drag_area()` uses it for each equivalent body of the supersonic area rule.

    Parameters
    ----------
    coefficients : Array
        The coefficients A_1, A_2, ..., A_N along the last axis [m]. A_1 is zero for a closed body.

    Returns
    -------
    Array
        The drag area D/q [m^2], with the shape of `coefficients` without its last axis.

    Examples
    --------
    >>> import aerosandbox.numpy as np
    >>> from aerosandbox.library.aerodynamics.transonic import sears_haack_drag, wave_drag_area_from_series
    >>> radius, length = 0.5, 10.0
    >>> A = np.array([0, 3 * np.pi * radius**2 / length, 0])
    >>> bool(np.isclose(wave_drag_area_from_series(A), sears_haack_drag(radius, length)))
    True
    """
    n = np.arange(1, coefficients.shape[-1] + 1)
    return np.pi / 4 * np.sum(np.adopt(coefficients) ** 2 * n, axis=-1)


@renamed_arguments
def mach_crit_Korn(CL, t_over_c, *, sweep_deg=0, kappa_A=0.95):
    """
    Predict the critical Mach number using the low-fidelity Korn Equation method.

    Derived in "Configuration Aerodynamics" by W.H. Mason, Sect. 7.5.2, pg. 7-18.

    Parameters
    ----------
    CL
        Sectional lift coefficient
    t_over_c
        Thickness-to-chord ratio
    sweep_deg
        Sweep angle, in degrees
    kappa_A
        Airfoil technology factor (0.95 for supercritical section, 0.87 for NACA 6-series)

    Returns
    -------
    Vectorizable
        The critical Mach number, above which wave drag starts to appear.
    """
    smooth_abs_CL = np.softmax(CL, -CL, hardness=10)

    M_dd = (
        kappa_A / np.cosd(sweep_deg)
        - t_over_c / np.cosd(sweep_deg) ** 2
        - smooth_abs_CL / (10 * np.cosd(sweep_deg) ** 3)
    )
    M_crit = M_dd - (0.1 / 80) ** (1 / 3)
    return M_crit


@old_argument_names(Cl="CL")
@renamed_arguments
def Cd_wave_Korn(CL, t_over_c, mach, *, sweep_deg=0, kappa_A=0.95):
    """
    Predict the wave drag coefficient using the low-fidelity Korn Equation method.

    Derived in "Configuration Aerodynamics" by W.H. Mason, Sect. 7.5.2, pg. 7-18.

    Parameters
    ----------
    CL
        Sectional lift coefficient. Before version 5, this was `Cl`, which works until version 6.
    t_over_c
        Thickness-to-chord ratio
    mach
        Freestream Mach number
    sweep_deg
        Sweep angle, in degrees
    kappa_A
        Airfoil technology factor (0.95 for supercritical section, 0.87 for NACA 6-series)

    Returns
    -------
    Vectorizable
        Wave drag coefficient
    """
    smooth_abs_CL = np.softmax(CL, -CL, hardness=10)

    mach = np.fmax(mach, 0)
    Mdd = (
        kappa_A / np.cosd(sweep_deg)
        - t_over_c / np.cosd(sweep_deg) ** 2
        - smooth_abs_CL / (10 * np.cosd(sweep_deg) ** 3)
    )
    Mcrit = Mdd - (0.1 / 80) ** (1 / 3)
    Cd_wave = np.where(mach > Mcrit, 20 * (mach - Mcrit) ** 4, 0)

    return Cd_wave


def approximate_CD_wave(
    mach,
    mach_crit,
    CD_wave_at_fully_supersonic,
):
    """
    Compute transonic wave drag with an approximate relation, based on an object's Mach number.

    Considered reasonably valid from Mach 0 up to around Mach 2 or 3-ish.

    Methodology is a combination of:

    * The methodology described in Raymer, "Aircraft Design: A Conceptual Approach",
      Section 12.5.10 Transonic Parasite Drag (pg. 449 in Ed. 2)

    and

    * The methodology described in W.H. Mason's Configuration Aerodynamics, Chapter 7.
      Transonic Aerodynamics of Airfoils and Wings.

    Parameters
    ----------
    mach
        Mach number at the operating point to be evaluated
    mach_crit
        Critical mach number, a function of the body geometry
    CD_wave_at_fully_supersonic
        The wave drag coefficient of the body at the speed that it first goes (effectively)
        fully supersonic.

        Here, that is taken to mean at the Mach 1.2 case.

        This value should probably be derived using something similar to a Sears-Haack
        relation for the body in question, with a markup depending on geometry smoothness.

        The CD_wave predicted by this function will match this value exactly at M=1.2 and
        M=1.05.

        The peak CD_wave that is predicted is ~1.23 * this value, which occurs at M=1.10.

        In the high-Mach limit, this function asymptotes at 0.80 * this value, as empirically
        stated by Raymer. However, this model is only approximate and is likely not valid for
        high-supersonic flows.

    Returns
    -------
    Vectorizable
        The approximate wave drag coefficient at the specified Mach number.

        The reference area is whatever the reference area used in the
        `CD_wave_at_fully_supersonic` parameter is.
    """
    mach_crit_max = 1 - (0.1 / 80) ** (1 / 3)

    mach_crit = -np.softmax(-mach_crit, -mach_crit_max, hardness=50)

    ### The following approximate relation is derived in W.H. Mason, "Configuration Aerodynamics", Chapter 7. Transonic Aerodynamics of Airfoils and Wings.
    ### Equation 7-8 on Page 7-19.
    ### This is in turn based on Lock's proposed empirically-derived shape of the drag rise, from Hilton, W.F., High Speed Aerodynamics, Longmans, Green & Co., London, 1952, pp. 47-49
    mach_dd = mach_crit + (0.1 / 80) ** (1 / 3)

    ### Model drag sections and cutoffs:
    return CD_wave_at_fully_supersonic * np.where(
        mach < mach_crit,
        0,
        np.where(
            mach < mach_dd,
            20 * (mach - mach_crit) ** 4,
            np.where(
                mach < 1.05,
                cubic_hermite_patch(
                    mach,
                    x_a=mach_dd,
                    x_b=1.05,
                    f_a=20 * (0.1 / 80) ** (4 / 3),
                    f_b=1,
                    dfdx_a=0.1,
                    dfdx_b=8,
                ),
                np.where(
                    mach < 1.2,
                    cubic_hermite_patch(
                        mach, x_a=1.05, x_b=1.2, f_a=1, f_b=1, dfdx_a=8, dfdx_b=-4
                    ),
                    np.blend(
                        switch=4 * 2 * (mach - 1.2) / (1.2 - 0.8),
                        value_switch_high=0.8,
                        value_switch_low=1.2,
                    ),
                    # 0.8 + 0.2 * np.exp(20 * (1.2 - mach))
                ),
            ),
        ),
    )


if __name__ == "__main__":
    mc = 0.6

    def drag(mach):
        return approximate_CD_wave(mach, mach_crit=mc, CD_wave_at_fully_supersonic=1)

    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    fig, ax = plt.subplots(1, 3, figsize=(10, 5))

    mach = np.linspace(0.0, 2, 10000)
    drag = drag(mach)
    ddragdm = np.gradient(drag, np.diff(mach)[0])
    dddragdm = np.gradient(ddragdm, np.diff(mach)[0])

    plt.sca(ax[0])
    plt.title("$C_D$")
    plt.ylabel("$C_{D, wave} / C_{D, wave, M=1.2}$")
    plt.plot(mach, drag)
    plt.ylim(-0.05, 1.5)

    # plt.ylim(-0.01, 0.05)

    plt.sca(ax[1])
    plt.title("$d(C_D)/d(M)$")
    plt.ylabel(r"$\frac{d(C_{D, wave})}{dM}$")
    plt.plot(mach, ddragdm)
    plt.ylim(-5, 15)

    plt.sca(ax[2])
    plt.title("$d^2(C_D)/d(M)^2$")
    plt.ylabel(r"$\frac{d^2(C_{D, wave})}{dM^2}$")
    plt.plot(mach, dddragdm)
    # plt.ylim(-5, 15)

    for a in ax:
        plt.sca(a)
        plt.xlim(0.6, 1.2)
        plt.xlabel("Mach [-]")

    p.show_plot()
