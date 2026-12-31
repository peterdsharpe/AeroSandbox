import aerosandbox.numpy as np
from aerosandbox.modeling.validity import declare_domain


def propeller_shaft_power_from_thrust(
    thrust_force,
    area_propulsive,
    airspeed,
    rho,
    propeller_coefficient_of_performance=0.8,
):
    """
    Give the shaft power required to generate a certain amount of thrust, using dynamic disc
    actuator theory.

    Also valid in hover and for static thrust (`airspeed=0`).

    Source: https://web.mit.edu/16.unified/www/FALL/thermodynamics/notes/node86.html

    Parameters
    ----------
    thrust_force
        Thrust force [N].
    area_propulsive
        Total disc area of all propulsive surfaces [m^2].
    airspeed
        Airspeed [m/s].
    rho
        Air density [kg/m^3].
    propeller_coefficient_of_performance
        Propeller coeff. of performance (due to viscous losses) [unitless]. 0.8 is a guess for a propeller
        that is well loaded. A small one at a low disk loading, as of a model airplane, loses more:
        take its power from `asb.BladeElementMomentum` instead.

    Returns
    -------
    float
        Shaft power [W].
    """
    wake_velocity = (airspeed**2 + 2 * thrust_force / (area_propulsive * rho)) ** 0.5
    velocity_at_disc = (airspeed + wake_velocity) / 2

    return thrust_force * velocity_at_disc / propeller_coefficient_of_performance


def mass_hpa_propeller(diameter, max_power, include_variable_pitch_mechanism=False):
    """
    Return the estimated mass of a propeller assembly for low-disc-loading applications
    (human powered airplane, paramotor, etc.).

    Parameters
    ----------
    diameter
        Diameter of the propeller [m].
    max_power
        Maximum power of the propeller [W].
    include_variable_pitch_mechanism : bool
        Does this propeller have a variable pitch mechanism?

    Returns
    -------
    float
        Estimated weight [kg].
    """

    mass_propeller = (
        0.495
        * (diameter / 1.25) ** 1.6
        * np.softmax(0.6, max_power / 14914, hardness=5) ** 2
    )  # Baselining to a 125cm E-Props Top 80 Propeller for paramotor, with some sketchy scaling assumptions
    # Parameters on diameter exponent and min power were chosen such that Daedalus propeller is roughly on the curve.

    mass_variable_pitch_mech = 216.8 / 800 * mass_propeller
    # correlation to Daedalus data: http://journals.sfu.ca/ts/index.php/ts/article/viewFile/760/718
    if include_variable_pitch_mechanism:
        mass_propeller += mass_variable_pitch_mech

    return mass_propeller


def mass_gearbox(
    power,
    rpm_in,
    rpm_out,
):
    r"""
    Estimate the mass of a gearbox.

    Based on data from NASA/TM-2009-215680, available here:
    https://ntrs.nasa.gov/archive/nasa/casi.ntrs.nasa.gov/20090042817.pdf

    R^2 = 0.92 to the data.

    To quote this document: "The correlation was developed based on actual weight
    data from over fifty rotorcrafts, tiltrotors, and turboprop aircraft."

    Data fits in the NASA document were thrown out and refitted to extrapolate more sensibly;
    see `AeroSandbox/studies/GearboxMassFits`.

    Parameters
    ----------
    power
        Shaft power through the gearbox [W].
    rpm_in
        RPM of the input to the gearbox [rpm].
    rpm_out
        RPM of the output of the gearbox [rpm].

    Returns
    -------
    float
        Estimated mass of the gearbox [kg].
    """
    power_hp = power / 745.7

    beta = (power_hp / rpm_out) ** 0.75 * (rpm_in / rpm_out) ** 0.15
    # Beta is a parametric value that tends to collapse the masses of gearboxes onto a line.
    # Data fit is considered tightly valid for gearboxes with 1 < beta < 100. Sensible extrapolations are made beyond that.
    declare_domain(
        "mass_gearbox",
        {"beta": (beta, 1, 100)},
        source="NASA/TM-2009-215680, refitted in `AeroSandbox/studies/GearboxMassFits`",
    )

    p1 = 1.0445171124733774
    p2 = 2.0083615496306910

    mass_lb = 10 ** (p1 * np.log10(beta) + p2)

    mass = mass_lb / 2.20462262185

    return mass


if __name__ == "__main__":
    import matplotlib.style as style

    style.use("seaborn-v0_8")

    # Daedalus propeller
    print(
        mass_hpa_propeller(
            diameter=3.4442,
            max_power=177.93 * 8.2,  # max thrust at cruise speed
            include_variable_pitch_mechanism=False,
        )
    )  # Should weight ca. 800 grams

    print(mass_gearbox(power=3000, rpm_in=6000, rpm_out=600))
