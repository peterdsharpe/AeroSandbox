import warnings

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox._callers import _user_stacklevel
from aerosandbox._renamed import guide_once, module_getattr
from aerosandbox.numpy._dispatch import _module, check_at_solution
from aerosandbox.modeling.validity import declare_domain

# import firefly_propulsion.propellant.oxamide_model as oxm
# from proptools import nozzle as ptn

# zeta_c_star = oxm.zeta_c_star
# chamber_pressure_max = oxm.p_c_max
# n = oxm.n


# Burn rate exponent [units: dimensionless]
# Value of 0.402 based on strand burner fit as of 2020-02-21
n = 0.402

# Oxamide parameter [units: dimensionless].
# Theoretically, lambda = 13.3 for a 80% AP + 20% HTPB propellant,
# which we have used as the basis for the no-metal propellant family
# since spring 2018.
# Previously, (e.g. in Matt's MS Thesis) we used a metalized propellant
# which had a lower theoretical value for lambda (~7).
# lamb = 13.3
# Value of 6.20 based on strand burner fit as of 2020-02-21
lamb = 6.20

# Burn rate coefficient at zero oxamide content
# [units: pascal**(-n) meter second**-1].
# This is for propellant in the motor.
# Based on strand burner fit for 400 um blend AP as of 2020-02-21
a_0 = 3.43 * 1.15 * (1e6) ** (-n) * 1e-3

# Strand burner burn rate reduction factor
strand_reduction_factor = 1 / 1.15

# Combustion efficiency [units: dimensionless].
zeta_c_star = 0.90

# Maximum chamber pressure the burn rate model is fit to [units: pascal].
chamber_pressure_max = 2.0e6

# Valid range of oxamide mass fraction values for the model.
# [units: dimensionless]
W_OM_VALID_RANGE = (0, 0.22)
OUT_OF_RANGE_ERROR_STRING = (
    "{:.3f} is outside the model valid range of {:.3f} <= w_om <= {:.3f}"
)


def burn_rate_coefficient(oxamide_fraction):
    """
    Model the propellant burn rate coefficient as a function of oxamide content.

    Valid from 0% to 15% oxamide. (This function does not check it, but `OptiSol.validity_report()` does.)

    Parameters
    ----------
    oxamide_fraction
        Oxamide mass fraction of the propellant.

    Returns
    -------
    a
        Propellant burn rate coefficient [units: `pascal**(-n) meter second**-1`].
    """
    declare_domain(
        "burn_rate_coefficient",
        {"oxamide_fraction": (oxamide_fraction, 0, 0.15)},
        source="Its docstring: a strand burner fit as of 2020-02-21",
    )
    return a_0 * (1 - oxamide_fraction) / (1 + lamb * oxamide_fraction)


def c_star(oxamide_fraction):
    """
    Model the characteristic velocity as a function of oxamide content.

    Valid from 0% to 20% oxamide. (This function does not check it, but `OptiSol.validity_report()` does.)

    Parameters
    ----------
    oxamide_fraction
        Oxamide mass fraction of the propellant.

    Returns
    -------
    c_star
        Ideal characteristic velocity [units: meter second**-1].
    """
    declare_domain(
        "c_star",
        {"oxamide_fraction": (oxamide_fraction, 0, 0.20)},
        source="Its docstring",
    )
    # oxamide_fraction = cas.fmax(oxamide_fraction, 0)
    coefs = [1380.2, -983.3, -697.1]
    return coefs[0] + coefs[1] * oxamide_fraction + coefs[2] * oxamide_fraction**2


def _dubious_min_combustion_pressure(oxamide_fraction):
    """
    Model the minimum pressure for stable combustion as a function of oxamide content.

    Note: this model is of DUBIOUS accuracy. Don't trust it.

    Parameters
    ----------
    oxamide_fraction
        Oxamide mass fraction of the propellant.

    Returns
    -------
    p_min
        Minimum pressure for stable combustion [Pa].
    """
    coefs = [7.73179444e00, 3.60886970e-01, 7.64587936e-03]
    p_min_MPa = coefs[0] * oxamide_fraction**2 + coefs[1] * oxamide_fraction + coefs[2]
    p_min = 1e6 * p_min_MPa
    return p_min  # Pa


# A model of dubious accuracy, private since 5.0; the old name works until version 6, with a `DeprecationWarning`
__getattr__ = module_getattr(
    globals(),
    hidden={
        "dubious_min_combustion_pressure": "aerosandbox.library.propulsion_small_solid_rocket._dubious_min_combustion_pressure"
    },
)


def gamma(oxamide_fraction):
    """
    Model the ratio of specific heats as a function of oxamide content.

    Parameters
    ----------
    oxamide_fraction
        Oxamide mass fraction of the propellant.

    Returns
    -------
    gamma
        Exhaust gas ratio of specific heats [units: dimensionless].
    """
    declare_domain(
        "gamma",
        {"oxamide_fraction": (oxamide_fraction, *W_OM_VALID_RANGE)},
        source="`W_OM_VALID_RANGE`, the valid range of the oxamide fraction of this module's models",
    )
    # oxamide_fraction = cas.fmax(oxamide_fraction, 0)

    coefs = [1.238, 0.216, -0.351]
    return coefs[0] + coefs[1] * oxamide_fraction + coefs[2] * oxamide_fraction**2


def _choked_pressure_ratio(model: str, chamber_pressure, exit_pressure, gamma):
    """
    Return exit_pressure / chamber_pressure, for the formulas of `model`, which take the nozzle as choked, with a sonic
    throat and a supersonic exit. Check that it is: that the chamber pressure is at least
    ((gamma + 1) / 2) ** (gamma / (gamma - 1)) times the exit pressure (1.79 for gamma = 1.238). Numbers outside raise a
    `ValueError`. For unknowns of an `Opti`, a solution outside warns (`np._dispatch.check_at_solution()`), and
    `OptiSol.validity_report()` says how far. While PyTorch compiles, and where JAX traces, this checks nothing.
    """
    critical_ratio = ((gamma + 1) / 2) ** (gamma / (gamma - 1))  # Of the pressures, where the exit is sonic
    # The exit pressure over the chamber pressure, in units of its critical value: at most 1 where the nozzle is choked
    critical_fraction = exit_pressure / chamber_pressure * critical_ratio
    message = (
        f"`{model}()` is for a choked nozzle, with a sonic throat, where the chamber pressure is at least "
        "((gamma + 1) / 2) ** (gamma / (gamma - 1)) times the exit pressure (1.79 for gamma = 1.238), but it is less "
        "(at least at one point)."
    )
    library = np.library_of(critical_fraction)
    if library == "unsolved":
        check_at_solution(
            lambda fraction: (
                message + " The solution is there, where the formula continues as that of subsonic flow (whose expansion "
                "ratio rises again toward the exit pressure). Start with a higher chamber pressure, or bound it."
                if onp.any(fraction > 1)
                else None
            ),
            critical_fraction,
        )
        declare_domain(
            model,
            {
                "exit_pressure / chamber_pressure * ((gamma + 1) / 2) ** (gamma / (gamma - 1))": (
                    critical_fraction,
                    0,
                    1,
                )
            },
            source="A choked nozzle, with a sonic throat (Rocket Propulsion Elements, 8th Edition, Chapter 3)",
        )
    elif not (library == "torch" and _module(library)._compiling()) and not np.is_symbolic(critical_fraction):
        if onp.any(np.get_value(critical_fraction) > 1):
            raise ValueError(message)
    return critical_fraction / critical_ratio  # Through the declared fraction, so that the report finds it


def expansion_ratio_from_pressure(
    chamber_pressure, exit_pressure, gamma, oxamide_fraction=None
):
    r"""
    Find the nozzle expansion ratio from the chamber and exit pressures.

    The expansion ratio is the area of the nozzle's exit divided by that of its throat. This is for a choked nozzle,
    with a sonic throat, where the chamber pressure is at least ((gamma + 1) / 2) ** (gamma / (gamma - 1)) times the
    exit pressure (1.79 for gamma = 1.238). Numbers below raise a `ValueError`. In an optimization, the formula
    continues smoothly below, down to the exit pressure, as that of subsonic flow, whose expansion ratio rises again
    there: a solve can end on it, and then warns (`OptiSol.validity_report()` says how far). Start an optimization with
    the chamber pressure above 1.79 times the exit pressure, or bound it so: at or below the exit pressure, the formula
    is NaN, and the solve fails at its first step.

    Reference: Rocket Propulsion Elements, 8th Edition, Equation 3-25

    Parameters
    ----------
    chamber_pressure : scalar
        Nozzle stagnation chamber pressure [units: pascal].
    exit_pressure : scalar
        Nozzle exit static pressure [units: pascal].
    gamma : scalar
        Exhaust gas ratio of specific heats [units: dimensionless].
    oxamide_fraction : scalar, optional
        Deprecated, and without effect since version 5.0: the expansion ratio does not depend on the propellant. A
        value given warns with a `DeprecationWarning`; leave it out. Before, a chamber pressure below the lowest at
        which the propellant burns steadily, by a model of doubtful accuracy, counted as that pressure, without notice.

    Returns
    -------
    scalar
        Expansion ratio, A_e / A_t [units: dimensionless].
    """
    if oxamide_fraction is not None:
        warnings.warn(
            "`expansion_ratio_from_pressure()`: `oxamide_fraction` has no effect since version 5.0, and is deprecated: "
            "leave it out. It is accepted until version 6." + guide_once(),
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )
    pressure_ratio = _choked_pressure_ratio(
        "expansion_ratio_from_pressure", chamber_pressure, exit_pressure, gamma
    )

    AtAe = (
        ((gamma + 1) / 2) ** (1 / (gamma - 1))
        * pressure_ratio ** (1 / gamma)
        * np.sqrt(
            (gamma + 1)
            / (gamma - 1)
            * (1 - pressure_ratio ** ((gamma - 1) / gamma))
        )
    )
    er = 1 / AtAe
    return er


def thrust_coefficient(chamber_pressure, exit_pressure, gamma, p_a=None, er=None):
    """
    Compute the nozzle thrust coefficient, C_F.

    The thrust coefficient is a figure of merit for the nozzle expansion process: the thrust
    divided by the chamber pressure and the area of the throat. This is for a choked nozzle, as
    `expansion_ratio_from_pressure()` is, with the same check.

    Reference: Equation 1-33a in Huzel and Huang.

    Parameters
    ----------
    chamber_pressure : scalar
        Nozzle stagnation chamber pressure [units: pascal].
    exit_pressure : scalar
        Nozzle exit static pressure [units: pascal].
    gamma : scalar
        Exhaust gas ratio of specific heats [units: dimensionless].
    p_a : scalar, optional
        Ambient pressure [units: pascal]. If None, then p_a = exit_pressure (i.e. matched
        expansion) is assumed, and the pressure-thrust term is zero.
    er : scalar, optional
        Nozzle area expansion ratio [units: dimensionless]. Must be provided if p_a is provided.

    Returns
    -------
    scalar
        The thrust coefficient, C_F [units: dimensionless].
    """
    if (p_a is None and er is not None) or (er is None and p_a is not None):
        raise ValueError("Both p_a and er must be provided.")
    pressure_ratio = _choked_pressure_ratio(
        "thrust_coefficient", chamber_pressure, exit_pressure, gamma
    )
    C_F = (
        2
        * gamma**2
        / (gamma - 1)
        * (2 / (gamma + 1)) ** ((gamma + 1) / (gamma - 1))
        * (1 - pressure_ratio ** ((gamma - 1) / gamma))
    ) ** 0.5
    if p_a is not None and er is not None:
        C_F += er * (exit_pressure - p_a) / chamber_pressure

    return C_F


if __name__ == "__main__":
    import plotly.express as px
    import pandas as pd

    # Oxamide Function tests
    oxamides = np.linspace(*W_OM_VALID_RANGE, 200)
    burn_rate_coefficients = burn_rate_coefficient(oxamides)
    c_stars = c_star(oxamides)
    min_combustion_pressures = _dubious_min_combustion_pressure(oxamides)
    gammas = gamma(oxamides)
    px.scatter(
        x=oxamides,
        y=burn_rate_coefficients,
        labels={"x": "Oxamide", "y": "Burn Rate Coeff"},
    ).show()
    px.scatter(x=oxamides, y=c_stars, labels={"x": "Oxamide", "y": "c_star"}).show()
    px.scatter(
        x=oxamides,
        y=min_combustion_pressures,
        labels={"x": "Oxamide", "y": "Min. Combustion Pressure"},
    ).show()
    px.scatter(x=oxamides, y=gammas, labels={"x": "Oxamide", "y": "Gamma"}).show()

    # # ER_from_P test
    chamber_pressure_inputs = np.logspace(5, 6, 200)
    exit_pressure_inputs = np.logspace(4, 4.6, 200)  # All choked: 2.5 times below the chamber pressures, or more
    ox_for_test = 0
    chamber_pressures = []
    exit_pressures = []
    ers = []
    for chamber_pressure in chamber_pressure_inputs:
        for exit_pressure in exit_pressure_inputs:
            chamber_pressures.append(chamber_pressure)
            exit_pressures.append(exit_pressure)
            ers.append(
                expansion_ratio_from_pressure(
                    chamber_pressure, exit_pressure, gamma(ox_for_test)
                )
            )
    data = pd.DataFrame(
        {
            "chamber_pressure": chamber_pressures,
            "exit_pressure": exit_pressures,
            "ers": ers,
        }
    )
    px.scatter_3d(
        data,
        x="chamber_pressure",
        y="exit_pressure",
        z="ers",
        color="ers",
        log_x=True,
        log_y=True,
        log_z=True,
    ).show()
