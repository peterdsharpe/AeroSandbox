import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Vectorizable
from aerosandbox.tools import units as u


def limit_load_factors(
    design_mass_TOGW: Vectorizable,
) -> tuple[Vectorizable, Vectorizable]:
    """
    Compute the required limit load factors in maneuvers for FAR Part 25 certification.

    From 14 CFR Part 25: "Airworthiness Standards: Transport Category Airplanes", Section
    25.337: "Limit maneuvering load factors". https://www.ecfr.gov/current/title-14/section-25.337

    The positive limit holds up to the design dive speed V_D. The negative limit holds up to the
    design cruise speed V_C, and shrinks linearly from there to 0 at V_D.

    These cover maneuvers only. Gusts can be more severe, and for transports there is no simple
    formula: Section 25.341 requires that gust loads "must be determined by dynamic analysis",
    with unsteady aerodynamics and structural flexibility. For a first concept, you can estimate
    them for a rigid airplane with
    `aerosandbox.library.aerodynamics.unsteady.airplane_response_to_gust()`, but that does not
    show compliance.

    Parameters
    ----------
    design_mass_TOGW : Vectorizable
        The design takeoff gross weight of the aircraft [kg].

    Returns
    -------
    tuple[Vectorizable, Vectorizable]
        A tuple with (positive load factor, negative load factor). These are the maximum
        positive and negative limit load factors that the aircraft should withstand in
        maneuvers for Part 25 certification.

    Examples
    --------
    >>> n_positive, n_negative = limit_load_factors(design_mass_TOGW=79000)  # Boeing 737-800
    >>> print(f"{n_positive:.2f}, {n_negative:.2f}")
    2.50, -1.00
    """
    positive_load_factor = np.softmax(
        np.softmin(
            2.1 + 24000 / (design_mass_TOGW / u.lbm + 10000), 3.8, softness=0.01
        ),
        2.5,
        softness=0.01,
    )
    return positive_load_factor, -np.ones_like(positive_load_factor)  # Of the shape of a batch, as the positive one
