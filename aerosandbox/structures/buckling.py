import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Vectorizable
from typing import Literal


def column_buckling_critical_load(
    elastic_modulus: Vectorizable,
    moment_of_inertia: Vectorizable,
    length: Vectorizable,
    boundary_condition_type: Literal[
        "pin-pin", "pin-clamp", "clamp-pin", "clamp-clamp", "clamp-free", "free-clamp"
    ] = "pin-pin",
    use_recommended_design_values: bool = True,
) -> Vectorizable:
    """
    Compute the critical load for a column or tube in compression to buckle via primary buckling.

    Uses Euler's classical critical load formula.

    Parameters
    ----------
    elastic_modulus : Vectorizable
        The elastic modulus of the material [Pa].
    moment_of_inertia : Vectorizable
        The moment of inertia of the cross-section [m^4].
    length : Vectorizable
        The length of the column [m].
    boundary_condition_type : {"pin-pin", "pin-clamp", "clamp-pin", "clamp-clamp", "clamp-free", "free-clamp"}
        The boundary condition type. Options are:

        - "pin-pin"
        - "pin-clamp"
        - "clamp-clamp"
        - "clamp-pin"
        - "clamp-free"
        - "free-clamp"
    use_recommended_design_values : bool
        Whether to use the recommended design value of K for a given boundary condition (True) or
        to use the less-conservative theoretical value (False).

        Recommended values are from Table C.1.8.1 in Steel Construction Manual, 8th edition,
        2nd revised printing, American Institute of Steel Construction, 1987 via WikiMedia:
        https://commons.wikimedia.org/wiki/File:ColumnEffectiveLength.png

    Returns
    -------
    Vectorizable
        The critical compressive load [N] for the column or tube to buckle via primary buckling.
    """
    if boundary_condition_type == "pin-pin":
        K = 1.00 if use_recommended_design_values else 1.00
    elif (
        boundary_condition_type == "pin-clamp" or boundary_condition_type == "clamp-pin"
    ):
        K = 0.80 if use_recommended_design_values else 0.70
    elif boundary_condition_type == "clamp-clamp":
        K = 0.65 if use_recommended_design_values else 0.50
    elif (
        boundary_condition_type == "clamp-free"
        or boundary_condition_type == "free-clamp"
    ):
        K = 2.10 if use_recommended_design_values else 2.00
    else:
        raise ValueError(
            f"{boundary_condition_type=!r} is not a valid option. "
            f"Valid options are: 'pin-pin', 'pin-clamp', 'clamp-pin', 'clamp-clamp', 'clamp-free', 'free-clamp'."
        )

    return np.pi**2 * elastic_modulus * moment_of_inertia / (K * length) ** 2


def thin_walled_tube_crippling_buckling_critical_load(
    elastic_modulus: Vectorizable,
    wall_thickness: Vectorizable,
    radius: Vectorizable,
    use_recommended_design_values: bool = True,
) -> Vectorizable:
    """
    Compute the critical load for a thin-walled tube in compression to fail in the crippling mode.

    (Note: you should also check for failure by primary buckling using the
    `column_buckling_critical_load()` function.)

    The crippling mode is a specific instability mode for tubes with thin walls when loaded in
    compression. It can be seen when you step on a soda can and it buckles inwards. The critical
    load for this mode is given by the following formula:

        stress_crippling = crippling_constant * (E * t / r)

    where E is the elastic modulus, t is the wall thickness, and r is the radius.

    A recommended value of crippling_constant = 0.3 is given in Raymer: Aircraft Design: A
    Conceptual Approach, 5th Edition, Eq. 14.33, pg. 554.

    A theoretically more accurate value of crippling_constant = 0.605 is given in the Air
    Force Stress Manual, Section 2.3.2.1, Eq. 2-20. This value assumes mu = 0.3, which is a
    good assumption for most metals.

    For more info, see the Air Force Stress Manual, Section 2.3.2.1:
    https://engineeringlibrary.org/reference/column-crippling-air-force-stress-manual

    And see Raymer: Aircraft Design: A Conceptual Approach, 5th Edition, pg. 554.

    Parameters
    ----------
    elastic_modulus : Vectorizable
        The elastic modulus of the material [Pa].
    wall_thickness : Vectorizable
        The wall thickness of the tube [m].
    radius : Vectorizable
        The radius of the tube [m].
    use_recommended_design_values : bool
        Whether to use the recommended design value of crippling_constant (True) or to use the
        less-conservative theoretical value (False).

    Returns
    -------
    Vectorizable
        The critical compressive load [N] for the tube to buckle in the crippling mode.

    Notes
    -----
    Real tubes buckle earlier than perfect ones, and the more so the thinner their wall is. So,
    even the recommended value is only safe up to radius / wall_thickness of about 170. Compared
    with the lower bound on test data in NASA SP-8007 ("Buckling of Thin-Walled Circular
    Cylinders", 1968), it is 1.5 times too high at radius / wall_thickness = 500, and 2.2 times too
    high at 1000. For such thin walls, multiply the theoretical value by the factor from there
    (for radius / wall_thickness up to 1500):

        1 - 0.901 * (1 - exp(-sqrt(radius / wall_thickness) / 16))
    """
    if use_recommended_design_values:
        crippling_stress_constant = 0.3
        # Taken from Raymer: Aircraft Design: A Conceptual Approach, 5th Edition, Eq. 14.33, pg. 554.
        #
        # According to the Air Force Stress Manual, Figure 2-67, this value should drop as radius/wall_thickness
        # increases.
    else:
        crippling_stress_constant = 0.605
        # Theoretically, this should be (3 * (1 - mu^2))^(-0.5), where mu is the Poisson's ratio.
        # Following the Air Force Stress Manual, Section 2.3.2.1, Eq. 2-20.
        # The above value assumes mu = 0.3, which is a good assumption for most metals.

    crippling_stress = crippling_stress_constant * (
        elastic_modulus * wall_thickness / radius
    )

    tube_xsec_area = 2 * np.pi * radius * wall_thickness

    crippling_load = crippling_stress * tube_xsec_area

    return crippling_load


def plate_buckling_critical_load(
    length: Vectorizable,
    width: Vectorizable,
    wall_thickness: Vectorizable,
    elastic_modulus: Vectorizable,
    poissons_ratio: Vectorizable = 0.33,
    side_boundary_condition_type: Literal[
        "clamp-clamp", "pin-pin", "pin-free", "free-pin", "free-free"
    ] = "clamp-clamp",
) -> Vectorizable:
    """
    Compute the critical compressive load for a plate to buckle via plate buckling.

    Assumes a rectangular plate with dimensions:

    - length
    - width
    - wall_thickness

    A compressive force is applied such that it is aligned with the length dimension of the plate.

    Note: if at least one side is supported, this function uses the buckling coefficients for
    infinitely-long plates (i.e., the long-plate assumption, length >> width). Because of this, the
    returned critical load does not actually depend on the `length` argument. For short plates
    (length less than a few times the width), these coefficients are conservative (the true
    critical load is higher).

    If both sides are free, nothing but the loaded ends holds the plate. It then buckles as a wide
    column, for which the critical load depends on the length.

    Uses constants from NACA TN3781.

    Methodology taken from "Stress Analysis Manual," Air Force Flight Dynamic Laboratory,
    Oct. 1986. Section 6.3: Axial Compression of Flat Plates.
    Reproduced at "Engineering Library":
    https://engineeringlibrary.org/reference/analysis-of-plates-axial-compression-air-force-stress-manual

    Parameters
    ----------
    length : Vectorizable
        The length of the plate [m]. Only used if both sides are free; see note above.
    width : Vectorizable
        The width of the plate [m].
    wall_thickness : Vectorizable
        The wall thickness of the plate [m].
    elastic_modulus : Vectorizable
        The elastic modulus of the material [Pa].
    poissons_ratio : Vectorizable
        The Poisson's ratio of the material [dimensionless].
    side_boundary_condition_type : {"clamp-clamp", "pin-pin", "pin-free", "free-pin", "free-free"}
        The boundary condition type at the sides of the plate. Options are:

        - "clamp-clamp"
        - "pin-pin"
        - "pin-free" or "free-pin", such as for the flange of an L-, T-, or I-section
        - "free-free", with the loaded ends pinned

    Returns
    -------
    Vectorizable
        The critical compressive load [N] for the plate to buckle via plate buckling.
    """

    ### Buckling coefficients `K` are the bare coefficients k_c for infinitely-long plates, for use in the
    ### buckling-stress equation sigma_cr = k_c * pi^2 * E / (12 * (1 - nu^2)) * (t/b)^2.
    ### [NACA TN3781, Eq. (1) and Table 7]
    if side_boundary_condition_type == "clamp-clamp":
        K = 6.98  # From NACA TN3781, Table 7 (clamped on all edges)
    elif side_boundary_condition_type == "pin-pin":
        K = 4.00  # From NACA TN3781, Table 7 (simply supported on all edges)
    elif side_boundary_condition_type in ("pin-free", "free-pin"):
        K = 0.425  # From NACA TN3781, Eq. (18) in the long-plate limit at nu_e = 0.3
        # (one unloaded edge simply supported, the other free); Table 7 rounds this to 0.43.
    elif side_boundary_condition_type == "free-free":
        return column_buckling_critical_load(
            elastic_modulus=elastic_modulus,
            moment_of_inertia=width * wall_thickness**3 / 12,
            length=length,
        )
    else:
        raise ValueError(
            f"{side_boundary_condition_type=!r} is not a valid option. "
            f"Valid options are: 'clamp-clamp', 'pin-pin', 'pin-free', 'free-pin', 'free-free'."
        )

    critical_buckling_load = (
        K
        * np.pi**2
        * elastic_modulus
        / (12 * (1 - poissons_ratio**2))
        * wall_thickness**3
        / width
    )

    return critical_buckling_load
