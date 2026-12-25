import aerosandbox.tools.units as u

"""
Applicable to:

* low-to-moderate performance (up to about 300 kt) light utility aircraft.
"""


def mass_landing_gear(
    gear_length: float,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
):
    """
    Calculate the mass of the landing gear.

    Parameters
    ----------
    gear_length : float
        The length of the landing gear, in meters.
    design_mass_TOGW : float
        The design takeoff gross weight of the aircraft, in kg. (The formula is for the landing weight, which is about
        the same for most light aircraft.)
    ultimate_load_factor : float
        The ultimate load factor at landing, not in flight. A usual value is 5.7.

    Returns
    -------
    float
        The mass of the landing gear, in kg.
    """
    return (
        0.054
        * (gear_length / u.inch) ** 0.501
        * (design_mass_TOGW / u.lbm * ultimate_load_factor) ** 0.684
    ) * u.lbm
