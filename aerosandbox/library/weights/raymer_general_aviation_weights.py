import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.units as u
from aerosandbox._renamed import renamed_arguments
from aerosandbox.library.weights.raymer_cargo_transport_weights import (
    _TYPICAL_GEAR_LOAD_FACTOR,
    _gear_load_factor,
    _thinnest,
)
from aerosandbox.library.weights.raymer_fudge_factors import advanced_composites
from aerosandbox.geometry.airplane import _index_of_wing


# From Raymer: "Aircraft Design: A Conceptual Approach", 5th Ed.
# Section 15.3.3: General Aviation Weights


@renamed_arguments
def mass_wing(
    wing: asb.Wing,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    mass_fuel_in_wing: float,
    cruise_op_point: asb.OperatingPoint,
    *,
    use_advanced_composites: bool = False,
    thickness_to_chord: float | None = None,
) -> float:
    """
    Compute the mass of a wing of a general aviation aircraft, according to Raymer's Aircraft
    Design: A Conceptual Approach.

    Note: Torenbeek's wing mass model is likely more accurate; see
    `aerosandbox.library.weights.torenbeek_weights.mass_wing()`.

    Parameters
    ----------
    wing : asb.Wing
        The wing object.
    design_mass_TOGW : float
        The design takeoff gross weight of the entire aircraft [kg].
    ultimate_load_factor : float
        The ultimate load factor of the aircraft.
    mass_fuel_in_wing : float
        The mass of fuel in the wing [kg]. If there is no fuel in the wing, set this to 0.

        Note: Model extrapolates strangely for infinitesimally-small-but-nonzero fuel masses;
        don't let an optimizer land here.
    cruise_op_point : asb.OperatingPoint
        The cruise operating point of the aircraft.
    use_advanced_composites : bool
        Whether to use advanced composites for the wing. If True, the wing mass is modified
        accordingly.
    thickness_to_chord : float | None
        Thickness-to-chord ratio of the airfoil [-]. For example, that of the root is
        `wing.xsecs[0].airfoil.max_thickness()`.
        If None, this uses a smooth minimum of those of the cross-sections: exact if they are all equal, and
        otherwise close to the thinnest, which gives the highest mass.

    Returns
    -------
    float
        The mass of the wing [kg].
    """
    # Raymer's factor W_fw^0.0035 is at least 1, and 1 without fuel in the wing: there, the derivative of the power is
    # infinite, and that of the factor 0. (Also for each case of a batch, and for tensors, with their derivatives.)
    has_fuel = mass_fuel_in_wing > 0
    fuel_weight_factor = np.where(
        has_fuel,
        np.softmax(
            (np.where(has_fuel, mass_fuel_in_wing, 1) / u.lbm) ** 0.0035, 1, hardness=1000
        ),
        1,
    )

    if thickness_to_chord is None:
        thickness_to_chord = _thinnest(
            [xsec.airfoil.max_thickness() for xsec in wing.xsecs]
        )

    cos_sweep = np.cosd(wing.mean_sweep_angle_deg())

    return (
        0.036
        * (wing.area("planform") / u.foot**2) ** 0.758
        * fuel_weight_factor
        * (wing.aspect_ratio() / cos_sweep**2) ** 0.6
        * (cruise_op_point.dynamic_pressure() / u.psf) ** 0.006
        * wing.taper_ratio() ** 0.04
        * (100 * thickness_to_chord / cos_sweep) ** -0.3
        * (design_mass_TOGW / u.lbm * ultimate_load_factor) ** 0.49
        * (advanced_composites["wing"] if use_advanced_composites else 1)
    ) * u.lbm


@renamed_arguments
def mass_hstab(
    hstab: asb.Wing,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    cruise_op_point: asb.OperatingPoint,
    *,
    use_advanced_composites: bool = False,
    thickness_to_chord: float | None = None,
) -> float:
    """
    Compute the mass of a horizontal stabilizer of a general aviation aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    hstab : asb.Wing
        The horizontal stabilizer object.
    design_mass_TOGW : float
        The design takeoff gross weight of the entire aircraft [kg].
    ultimate_load_factor : float
        The ultimate load factor of the aircraft.
    cruise_op_point : asb.OperatingPoint
        The cruise operating point of the aircraft.
    use_advanced_composites : bool
        Whether to use advanced composites for the horizontal stabilizer. If True, the hstab
        mass is modified accordingly.
    thickness_to_chord : float | None
        Thickness-to-chord ratio of the airfoil [-]. For example, that of the root is
        `hstab.xsecs[0].airfoil.max_thickness()`.
        If None, this uses a smooth minimum of those of the cross-sections: exact if they are all equal, and
        otherwise close to the thinnest, which gives the highest mass.

    Returns
    -------
    float
        The mass of the horizontal stabilizer [kg].
    """
    if thickness_to_chord is None:
        thickness_to_chord = _thinnest(
            [xsec.airfoil.max_thickness() for xsec in hstab.xsecs]
        )

    cos_sweep = np.cosd(hstab.mean_sweep_angle_deg())

    return (
        0.016
        * (design_mass_TOGW / u.lbm * ultimate_load_factor) ** 0.414
        * (cruise_op_point.dynamic_pressure() / u.psf) ** 0.168
        * (hstab.area("planform") / u.foot**2) ** 0.896
        * (100 * thickness_to_chord / cos_sweep) ** -0.12
        * (hstab.aspect_ratio() / cos_sweep**2) ** 0.043
        * hstab.taper_ratio() ** -0.02
        * (advanced_composites["tails"] if use_advanced_composites else 1)
    ) * u.lbm


@renamed_arguments
def mass_vstab(
    vstab: asb.Wing,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    cruise_op_point: asb.OperatingPoint,
    *,
    is_t_tail: bool = False,
    use_advanced_composites: bool = False,
    thickness_to_chord: float | None = None,
) -> float:
    """
    Compute the mass of a vertical stabilizer of a general aviation aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    vstab : asb.Wing
        The vertical stabilizer object.
    design_mass_TOGW : float
        The design takeoff gross weight of the entire aircraft [kg].
    ultimate_load_factor : float
        The ultimate load factor of the aircraft.
    cruise_op_point : asb.OperatingPoint
        The cruise operating point of the aircraft.
    is_t_tail : bool
        Whether the aircraft is a T-tail or not.
    use_advanced_composites : bool
        Whether to use advanced composites for the vertical stabilizer. If True, the vstab mass
        is modified accordingly.
    thickness_to_chord : float | None
        Thickness-to-chord ratio of the airfoil [-]. For example, that of the root is
        `vstab.xsecs[0].airfoil.max_thickness()`.
        If None, this uses a smooth minimum of those of the cross-sections: exact if they are all equal, and
        otherwise close to the thinnest, which gives the highest mass.

    Returns
    -------
    float
        The mass of the vertical stabilizer [kg].
    """
    if thickness_to_chord is None:
        thickness_to_chord = _thinnest(
            [xsec.airfoil.max_thickness() for xsec in vstab.xsecs]
        )

    cos_sweep = np.cosd(vstab.mean_sweep_angle_deg())

    return (
        0.073
        * (1 + (0.2 if is_t_tail else 0))
        * (design_mass_TOGW / u.lbm * ultimate_load_factor) ** 0.376
        * (cruise_op_point.dynamic_pressure() / u.psf) ** 0.122
        * (vstab.area("planform") / u.foot**2) ** 0.873
        * (100 * thickness_to_chord / cos_sweep) ** -0.49
        * (vstab.aspect_ratio() / cos_sweep**2) ** 0.357
        * vstab.taper_ratio() ** 0.039
        * (advanced_composites["tails"] if use_advanced_composites else 1)
    ) * u.lbm


@renamed_arguments
def mass_fuselage(
    fuselage: asb.Fuselage,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    L_over_D: float,
    cruise_op_point: asb.OperatingPoint,
    wing_to_tail_distance: float,
    *,
    pressure_differential: float = 0.0,
    use_advanced_composites: bool = False,
) -> float:
    """
    Compute the mass of a fuselage of a general aviation aircraft, according to Raymer's
    Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    fuselage : asb.Fuselage
        The fuselage object.
        A fuselage with `symmetric=True` has the wetted area and volume of itself and its mirror image (see
        `Fuselage`): for one body, pass one of `airplane.fuselages`.
    design_mass_TOGW : float
        The design takeoff gross weight of the entire aircraft [kg].
    ultimate_load_factor : float
        The ultimate load factor of the aircraft.
    L_over_D : float
        The lift-to-drag ratio of the aircraft in cruise.
    cruise_op_point : asb.OperatingPoint
        The cruise operating point of the aircraft.
    wing_to_tail_distance : float
        The distance between the wing root-quarter-chord-point and the tail
        root-quarter-chord-point of the aircraft [m].
    pressure_differential : float
        The absolute value of the pressure differential across the fuselage [Pa].
    use_advanced_composites : bool
        Whether to use advanced composites for the fuselage. If True, the fuselage mass is
        modified accordingly.

    Returns
    -------
    float
        The mass of the fuselage [kg].
    """

    mass_fuselage_without_pressurization = (
        0.052
        * (fuselage.area_wetted() / u.foot**2) ** 1.086
        * (design_mass_TOGW / u.lbm * ultimate_load_factor) ** 0.177
        * (wing_to_tail_distance / u.foot) ** -0.051
        * (L_over_D) ** -0.072
        * (cruise_op_point.dynamic_pressure() / u.psf) ** 0.241
        * (advanced_composites["fuselage/nacelle"] if use_advanced_composites else 1)
    ) * u.lbm

    # Raymer's (V * dp)^0.271, as a product of powers: without pressurization, the default, its derivatives by the
    # size of the fuselage are 0, where those of the power of the product would be 0 * infinity
    mass_pressurization_components = (
        11.9
        * (fuselage.volume() / u.foot**3) ** 0.271
        * (pressure_differential / u.psi) ** 0.271
    ) * u.lbm

    return mass_fuselage_without_pressurization + mass_pressurization_components


@renamed_arguments
def mass_main_landing_gear(
    main_gear_length: float,
    design_mass_TOGW: float,
    *,
    n_gear: float | None = None,
    is_retractable: bool = True,
    use_advanced_composites: bool = False,
    gear_load_factor: float = _TYPICAL_GEAR_LOAD_FACTOR,
) -> float:
    """
    Compute the mass of the main landing gear of a general aviation aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    main_gear_length : float
        The length of the main landing gear [m].
    design_mass_TOGW : float
        The design takeoff gross weight of the entire aircraft [kg].
    n_gear : float | None
        Deprecated: the name of `gear_load_factor` before version 5.0, which said that it was the
        number of gears. If given, it is the gear load factor, with a `DeprecationWarning`; given
        together with `gear_load_factor`, even 3, it raises a `TypeError`.
    is_retractable : bool
        Whether the main landing gear is retractable or not.
    use_advanced_composites : bool
        Whether to use advanced composites for the main landing gear. If True, the main landing
        gear mass is modified accordingly.
    gear_load_factor : float
        Limit load factor of the landing gear at touchdown [-]. Raymer's equations multiply it by
        1.5 to get the ultimate landing load factor. By default, his typical value of 3, for light
        airplanes and transports.

    Returns
    -------
    float
        The mass of the main landing gear [kg].
    """
    gear_load_factor = _gear_load_factor("mass_main_landing_gear()", n_gear, gear_load_factor)

    ultimate_landing_load_factor = gear_load_factor * 1.5

    # Raymer Section 15.2: the whole gear is 5.7% of TOGW, or 1.4% of TOGW less if it is fixed.
    return (
        0.095
        * (ultimate_landing_load_factor * design_mass_TOGW / u.lbm) ** 0.768
        * (main_gear_length / u.inch / 12) ** 0.409
        * (advanced_composites["landing_gear"] if use_advanced_composites else 1)
        * (((5.7 - 1.4) / 5.7) if not is_retractable else 1)
    ) * u.lbm


@renamed_arguments
def mass_nose_landing_gear(
    nose_gear_length: float,
    design_mass_TOGW: float,
    *,
    n_gear: float | None = None,
    is_retractable: bool = True,
    use_advanced_composites: bool = False,
    gear_load_factor: float = _TYPICAL_GEAR_LOAD_FACTOR,
) -> float:
    """
    Compute the mass of the nose landing gear of a general aviation aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    nose_gear_length : float
        The length of the nose landing gear [m].
    design_mass_TOGW : float
        The design takeoff gross weight of the entire aircraft [kg].
    n_gear : float | None
        Deprecated: the name of `gear_load_factor` before version 5.0, which said that it was the
        number of gears. If given, it is the gear load factor, with a `DeprecationWarning`; given
        together with `gear_load_factor`, even 3, it raises a `TypeError`.
    is_retractable : bool
        Whether the nose landing gear is retractable or not.
    use_advanced_composites : bool
        Whether to use advanced composites for the nose landing gear. If True, the nose landing
        gear mass is modified accordingly.
    gear_load_factor : float
        Limit load factor of the landing gear at touchdown [-]. Raymer's equations multiply it by
        1.5 to get the ultimate landing load factor. By default, his typical value of 3, for light
        airplanes and transports.

    Returns
    -------
    float
        The mass of the nose landing gear [kg].
    """
    gear_load_factor = _gear_load_factor("mass_nose_landing_gear()", n_gear, gear_load_factor)

    ultimate_landing_load_factor = gear_load_factor * 1.5

    # Raymer Section 15.2: the whole gear is 5.7% of TOGW, or 1.4% of TOGW less if it is fixed.
    return (
        0.125
        * (ultimate_landing_load_factor * design_mass_TOGW / u.lbm) ** 0.566
        * (nose_gear_length / u.inch / 12) ** 0.845
        * (advanced_composites["landing_gear"] if use_advanced_composites else 1)
        * (((5.7 - 1.4) / 5.7) if not is_retractable else 1)
    ) * u.lbm


def mass_engines_installed(
    n_engines: int,
    mass_per_engine: float,
) -> float:
    """
    Compute the mass of the engines installed on a general aviation aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach. Includes propellers and engine mounts.

    Parameters
    ----------
    n_engines : int
        The number of engines installed on the aircraft.
    mass_per_engine : float
        The mass of a single engine [kg].

    Returns
    -------
    float
        The mass of the engines installed on the aircraft [kg].
    """
    return (2.575 * (mass_per_engine / u.lbm) ** 0.922 * n_engines) * u.lbm


@renamed_arguments
def mass_fuel_system(
    fuel_volume: float,
    n_tanks: int,
    n_engines: int,
    *,
    fraction_in_integral_tanks: float = 0.5,
) -> float:
    """
    Compute the mass of the fuel system (e.g., tanks, pumps, but not the fuel itself) for a
    general aviation aircraft, according to Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    fuel_volume : float
        The volume of fuel in the aircraft [m^3].
    n_tanks : int
        The number of fuel tanks in the aircraft.
    n_engines : int
        The number of engines in the aircraft.
    fraction_in_integral_tanks : float
        The fraction of the fuel volume that is in integral tanks, as opposed to protected
        tanks.

    Returns
    -------
    float
        The mass of the fuel system [kg].
    """
    return (
        2.49
        * (fuel_volume / u.gallon) ** 0.726
        * (1 + fraction_in_integral_tanks) ** -0.363
        * n_tanks**0.242
        * n_engines**0.157
    ) * u.lbm


@renamed_arguments
def mass_flight_controls(
    airplane: asb.Airplane,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    *,
    fuselage: asb.Fuselage | None = None,
    main_wing: "asb.Wing | str | None" = None,
) -> float:
    """
    Compute the mass of the flight controls for a general aviation aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    airplane : asb.Airplane
        The airplane for which to compute the flight controls mass.
    design_mass_TOGW : float
        The design takeoff gross weight of the entire aircraft [kg].
    ultimate_load_factor : float
        The ultimate load factor of the aircraft.
    fuselage : asb.Fuselage | None
        The fuselage to use for computing the flight controls mass. If fuselage is None, or if
        there are no fuselages in the airplane object, the flight controls mass will be computed
        without a fuselage.
    main_wing : asb.Wing | str | None
        The main wing to use for computing the flight controls mass, or its name. If main_wing is None, this
        is the one that `airplane.main_wing` names, or the only wing. If there are no wings in
        the airplane object, the flight controls mass will be computed without a main wing.

    Returns
    -------
    float
        The mass of the flight controls [kg].
    """

    ### Handle the fuselage argument and get the fuselage length factor
    if fuselage is None:
        if len(airplane.fuselages) == 0:
            pass
        elif len(airplane.fuselages) == 1:
            fuselage = airplane.fuselages[0]
        else:
            raise ValueError(
                "More than one fuselage is present in the airplane. Please specify which fuselage to use "
                "for computing flight control system mass."
            )

    if fuselage is not None:
        fuselage_length_factor = (fuselage.length() / u.foot) ** 1.536
    else:
        fuselage_length_factor = 1

    ### Handle the main wing argument and get the wing span factor
    if isinstance(main_wing, str):
        main_wing = airplane.wings[_index_of_wing(airplane.wings, main_wing, "main_wing")]
    if main_wing is None:
        if len(airplane.wings) == 0:
            pass
        elif len(airplane.wings) == 1 or airplane.main_wing is not None:
            main_wing = airplane._get_main_wing()
        else:
            raise ValueError(
                "More than one wing is present in the airplane. Please specify which wing is the main "
                "wing, using the `main_wing` argument of the airplane or of this function."
            )

    if main_wing is not None:
        wing_span_factor = (main_wing.span() / u.foot) ** 0.371
    else:
        wing_span_factor = 1

    # ### Compute how many functions the control surfaces are performing (e.g., aileron, elevator, flap, rudder, etc.)
    # N_functions_performed_by_controls = 0
    # for wing in airplane.wings:
    #     N_functions_performed_by_controls += len(wing.get_control_surface_names())
    #
    # ### Compute the control surface area
    # control_surface_area = 0
    # for wing in airplane.wings:
    #     control_surface_area += wing.control_surface_area()

    return (
        0.053
        * fuselage_length_factor
        * wing_span_factor
        * (design_mass_TOGW / u.lbm * ultimate_load_factor * 1e-4) ** 0.80
    ) * u.lbm


@renamed_arguments
def mass_hydraulics(
    fuselage_width: float | None,
    cruise_op_point: asb.OperatingPoint,
    design_mass_TOGW: float,
    *,
    K_h: float | None = None,
) -> float:
    """
    Compute the mass of the hydraulics for a general aviation aircraft, according to Raymer's
    Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    fuselage_width : float | None
        Ignored: Raymer's equation does not use it. It keeps its place for calls by position,
        such as `mass_hydraulics(None, cruise_op_point, design_mass_TOGW)`.
    cruise_op_point : asb.OperatingPoint
        The cruise operating point of the aircraft.
    design_mass_TOGW : float
        The design takeoff gross weight of the entire aircraft [kg]. Before version 5.0, it
        could be left out, and the mass was then near zero.
    K_h : float | None
        Raymer's factor for the kind of hydraulic system [-]. If None, uses a fit to these values
        as a function of the cruise Mach number:

        * 0.013 for a light airplane with hydraulic brakes only. (Raymer then uses a Mach number
          of 0.1 in the equation, whatever the real one is.)

        * 0.05 for low subsonic airplanes with hydraulics for brakes and retracts only

        * 0.11 for medium subsonic airplanes with hydraulics for flaps

        * 0.12 for high subsonic airplanes with hydraulic flight controls

    Returns
    -------
    float
        The mass of the hydraulics [kg].
    """
    mach = cruise_op_point.mach()

    if K_h is None:
        K_h = 0.16472092991402892 * mach**0.8327375101470056
        # This is a curve fit to a few points that Raymer gives in his book: (0.1, 0.013),
        # (0.25, 0.05), (0.5, 0.11), and (0.75, 0.12), as (Mach number, K_h).

    W = design_mass_TOGW / u.lbm

    return (K_h * W**0.8 * mach**0.5) * u.lbm


def mass_avionics(
    mass_uninstalled_avionics: float,
) -> float:
    """
    Compute the mass of the avionics for a general aviation aircraft, according to Raymer's
    Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    mass_uninstalled_avionics : float
        The mass of the avionics, before installation [kg].

    Returns
    -------
    float
        The mass of the avionics, as installed [kg].
    """
    return (2.117 * (mass_uninstalled_avionics / u.lbm) ** 0.933) * u.lbm


def mass_electrical(
    fuel_system_mass: float,
    avionics_mass: float,
) -> float:
    """
    Compute the mass of the electrical system for a general aviation aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    fuel_system_mass : float
        The mass of the fuel system [kg].
    avionics_mass : float
        The mass of the avionics [kg].

    Returns
    -------
    float
        The mass of the electrical system [kg].
    """

    fuel_and_avionics_masses = fuel_system_mass + avionics_mass

    return (12.57 * (fuel_and_avionics_masses / u.lbm) ** 0.51) * u.lbm


def mass_air_conditioning_and_anti_ice(
    design_mass_TOGW: float,
    n_crew: int,
    n_pax: int,
    mass_avionics: float,
    cruise_op_point: asb.OperatingPoint,
):
    """
    Compute the mass of the air conditioning and anti-ice system for a general aviation
    aircraft, according to Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    design_mass_TOGW : float
        The design takeoff gross weight of the entire airplane [kg].
    n_crew : int
        The number of crew members.
    n_pax : int
        The number of passengers.
    mass_avionics : float
        The mass of the avionics [kg].
    cruise_op_point : asb.OperatingPoint
        The cruise operating point of the aircraft.

    Returns
    -------
    float
        The mass of the air conditioning and anti-ice system [kg].
    """
    mach = cruise_op_point.mach()

    return (
        0.265
        * (design_mass_TOGW / u.lbm) ** 0.52
        * (n_crew + n_pax) ** 0.68
        * (mass_avionics / u.lbm) ** 0.17
        * mach**0.08
    ) * u.lbm


def mass_furnishings(
    design_mass_TOGW: float,
):
    """
    Compute the mass of the furnishings for a general aviation aircraft, according to Raymer's
    Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    design_mass_TOGW : float
        The design takeoff gross weight of the entire airplane [kg].

    Returns
    -------
    float
        The mass of the furnishings [kg].
    """
    return np.softmax(
        0.0582 * design_mass_TOGW - 65 * u.lbm,
        0,
        softness=10 * u.lbm,
    )
