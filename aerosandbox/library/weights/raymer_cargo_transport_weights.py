"""
Weights of cargo/transport airplanes, from Raymer, Aircraft Design: A Conceptual Approach, 5th Ed.,
Section 15.3.2: Cargo/Transport Weights.

Calibrate these before you rely on them. The coefficients here agree with Raymer's, but the sums of
these component masses come out at about 80% of the empty masses of real jet transports. The table
below compares them with published weight statements (of Stanford's course AA241, "Sample Aircraft
Weight Statements"), as (mass from this module) / (published mass):

                             DC-9-30     737-200    DC-10-10     747-100
    Empty mass                  0.84        0.82        0.79        0.94
    Wing                        0.77        0.74        1.02        1.19
    Furnishings and seats       0.53        0.54        0.36        0.42
    Hydraulics                  0.20        0.17        0.06        0.06
    Propulsion, less engines    0.27        0.37        0.21        0.27
    Landing gear                1.22        1.29        1.30        1.40
    Nacelles                    1.29        1.29        0.80        0.88

So, for an airplane like one that exists, scale the sum by (its published empty mass) / (its sum from
this module). Without such an airplane, a factor of about 1.25 on the sum is a fair first guess.
"""

import warnings
from collections.abc import Sequence

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.units as u
from aerosandbox.numpy.typing import Array, Vectorizable
from aerosandbox._callers import _user_stacklevel
from aerosandbox._renamed import guide, renamed_arguments, with_guide
from aerosandbox.library.weights.raymer_fudge_factors import advanced_composites
from aerosandbox.geometry.airplane import _index_of_wing


def _thinnest(thickness_to_chord_ratios: Sequence[Vectorizable] | Array) -> Vectorizable:
    """
    Return a smooth minimum of thickness-to-chord ratios: their mean, weighted by exp(-t / s), with s = 1% of their
    mean. It is exact when all are equal, whatever their number, and lies between the thinnest and the mean: within a
    few s of the thinnest, and closer the more the others are thicker than s. A hard minimum would have a kink where
    two of them cross.
    """
    t = np.array(thickness_to_chord_ratios)
    mean = np.mean(t)
    exponents = (mean - t) / (0.01 * mean)  # Up to 100, for the thinnest
    # Less the largest, which cancels in the ratio, so that none overflows, also in single precision
    weights = np.exp(exponents - np.max(exponents))
    return np.sum(weights * t) / np.sum(weights)


class _Typical(float):
    """A default of a number, told apart from the same number given, such as Raymer's typical gear load factor."""


_TYPICAL_GEAR_LOAD_FACTOR = _Typical(3.0)


def _gear_load_factor(owner: str, n_gear: float | None, gear_load_factor: float) -> float:
    """
    The gear load factor of a function of landing gear: `gear_load_factor`, or `n_gear`, its name before version 5.0,
    with a `DeprecationWarning`. That name was documented as the number of gears, with defaults of 2 and 1.
    """
    if n_gear is None:
        return gear_load_factor
    if type(gear_load_factor) is not _Typical:  # Given, also as 3.0
        raise with_guide(TypeError(f"{owner}: give `gear_load_factor` alone: `n_gear` is its old name."))
    warnings.warn(
        f"{owner}: `n_gear` is now `gear_load_factor`. It was never a number of gears, but Raymer's load factor of "
        "the gear at touchdown, which is 3.0 by default since version 5.0 (his typical value). The old name works "
        "until version 6." + guide(),
        DeprecationWarning,
        stacklevel=_user_stacklevel(),
    )
    return n_gear


def _has_control_surfaces(wing: asb.Wing) -> bool:
    # Those of the last cross-section do not count, as in `Wing.control_surface_area()`.
    return any(len(xsec.control_surfaces) > 0 for xsec in wing.xsecs[:-1])


@renamed_arguments
def mass_wing(
    wing: asb.Wing,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    *,
    use_advanced_composites: bool = False,
    thickness_to_chord: float | None = None,
    control_surface_area: float | None = None,
) -> float:
    """
    Compute the mass of the wing for a cargo/transport aircraft, according to Raymer's Aircraft
    Design: A Conceptual Approach.

    Note: Torenbeek's wing mass model is likely more accurate; see
    `aerosandbox.library.weights.torenbeek_weights.mass_wing()`.

    Parameters
    ----------
    wing : asb.Wing
        The wing object.
    design_mass_TOGW : float
        The design take-off gross weight of the entire airplane [kg].
    ultimate_load_factor : float
        Ultimate load factor of the airplane.
    use_advanced_composites : bool
        Whether to use advanced composites for the wing. If True, the wing mass is modified
        accordingly.
    thickness_to_chord : float | None
        Thickness-to-chord ratio of the airfoil [-]. Raymer's equation uses that of the root, which
        you can get from `wing.xsecs[0].airfoil.max_thickness()`.
        If None, this uses a smooth minimum of those of the cross-sections: exact if they are all equal, and
        otherwise close to the thinnest, which gives the highest mass.
    control_surface_area : float | None
        Total area of the control surfaces on the wing, including flaps [m^2]. If None, this is the
        area of the wing's `ControlSurface` objects, or, if it has none, 10% of the wing area. (The
        weight module of Stanford's SUAVE assumes this share too. The mass is proportional to this
        area to the power of 0.1, so that its accuracy matters little.)

    Returns
    -------
    float
        Wing mass [kg].
    """
    if thickness_to_chord is None:
        thickness_to_chord = _thinnest(
            [xsec.airfoil.max_thickness() for xsec in wing.xsecs]
        )

    if control_surface_area is None:
        if _has_control_surfaces(wing):
            control_surface_area = wing.control_surface_area()
        else:
            control_surface_area = 0.10 * wing.area("planform")

    return (
        0.0051
        * (design_mass_TOGW / u.lbm * ultimate_load_factor) ** 0.557
        * (wing.area("planform") / u.foot**2) ** 0.649
        * wing.aspect_ratio() ** 0.5
        * thickness_to_chord**-0.4
        * (1 + wing.taper_ratio()) ** 0.1
        * np.cosd(wing.mean_sweep_angle_deg()) ** -1
        * (control_surface_area / u.foot**2) ** 0.1
        * (advanced_composites["wing"] if use_advanced_composites else 1)
    ) * u.lbm


@renamed_arguments
def mass_hstab(
    hstab: asb.Wing,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    wing_to_hstab_distance: float,
    fuselage_width_at_hstab_intersection: float,
    *,
    aircraft_y_radius_of_gyration: float | None = None,
    use_advanced_composites: bool = False,
) -> float:
    """
    Compute the mass of the horizontal stabilizer for a cargo/transport aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    hstab : asb.Wing
        The horizontal stabilizer object. An all-moving stabilizer is 14.3% heavier. To model one,
        give it a `ControlSurface` with `hinge_point=0`, which covers the whole chord.
    design_mass_TOGW : float
        The design take-off gross weight of the entire airplane [kg].
    ultimate_load_factor : float
        Ultimate load factor of the airplane.
    wing_to_hstab_distance : float
        Distance from the wing's root-quarter-chord-point to the hstab's
        root-quarter-chord-point [m].
    fuselage_width_at_hstab_intersection : float
        Width of the fuselage at the intersection of the wing and hstab [m].
    aircraft_y_radius_of_gyration : float | None
        Radius of gyration of the aircraft about the y-axis [m]. If None, estimates this as
        `0.3 * wing_to_hstab_distance`.
    use_advanced_composites : bool
        Whether to use advanced composites for the hstab. If True, the hstab mass is modified
        accordingly.

    Returns
    -------
    float
        The mass of the horizontal stabilizer [kg].
    """
    if aircraft_y_radius_of_gyration is None:
        aircraft_y_radius_of_gyration = 0.3 * wing_to_hstab_distance

    area = hstab.area()

    ### Determine if the hstab is all-moving or not
    control_surfaces = [cs for xsec in hstab.xsecs for cs in xsec.control_surfaces]
    all_moving = len(control_surfaces) > 0 and all(
        cs.hinge_point <= 0 if cs.trailing_edge else cs.hinge_point >= 1
        for cs in control_surfaces
    )
    # An all-moving hstab has no separate elevator.
    elevator_area = 0 if all_moving else hstab.control_surface_area()

    return (
        0.0379
        * (1.143 if all_moving else 1)
        * (1 + fuselage_width_at_hstab_intersection / hstab.span()) ** -0.25
        * (design_mass_TOGW / u.lbm) ** 0.639
        * ultimate_load_factor**0.10
        * (area / u.foot**2) ** 0.75
        * (wing_to_hstab_distance / u.foot) ** -1
        * (aircraft_y_radius_of_gyration / u.foot) ** 0.704
        * np.cosd(hstab.mean_sweep_angle_deg()) ** -1
        * hstab.aspect_ratio() ** 0.166
        * (1 + elevator_area / area) ** 0.1
        * (advanced_composites["tails"] if use_advanced_composites else 1)
    ) * u.lbm


@renamed_arguments
def mass_vstab(
    vstab: asb.Wing,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    wing_to_vstab_distance: float,
    *,
    is_t_tail: bool = False,
    aircraft_z_radius_of_gyration: float | None = None,
    use_advanced_composites: bool = False,
    thickness_to_chord: float | None = None,
) -> float:
    """
    Compute the mass of the vertical stabilizer for a cargo/transport aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    vstab : asb.Wing
        The vertical stabilizer object.
    design_mass_TOGW : float
        The design take-off gross weight of the entire airplane [kg].
    ultimate_load_factor : float
        Ultimate load factor of the airplane.
    wing_to_vstab_distance : float
        Distance from the wing's root-quarter-chord-point to the vstab's
        root-quarter-chord-point [m].
    is_t_tail : bool
        Whether the airplane is a T-tail or not.
    aircraft_z_radius_of_gyration : float | None
        The z-radius of gyration of the entire airplane [m]. If None, estimates this as
        `1 * wing_to_vstab_distance`.
    use_advanced_composites : bool
        Whether to use advanced composites for the vstab. If True, the vstab mass is modified
        accordingly.
    thickness_to_chord : float | None
        Thickness-to-chord ratio of the airfoil [-]. Raymer's equation uses that of the root, which
        you can get from `vstab.xsecs[0].airfoil.max_thickness()`.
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

    if aircraft_z_radius_of_gyration is None:
        aircraft_z_radius_of_gyration = 1 * wing_to_vstab_distance

    return (
        0.0026
        * (1 + (1 if is_t_tail else 0)) ** 0.225
        * (design_mass_TOGW / u.lbm) ** 0.556
        * ultimate_load_factor**0.536
        * (wing_to_vstab_distance / u.foot) ** -0.5
        * (vstab.area("planform") / u.foot**2) ** 0.5
        * (aircraft_z_radius_of_gyration / u.foot) ** 0.875
        * np.cosd(vstab.mean_sweep_angle_deg()) ** -1
        * vstab.aspect_ratio() ** 0.35
        * thickness_to_chord**-0.5
        * (advanced_composites["tails"] if use_advanced_composites else 1)
    ) * u.lbm


@renamed_arguments
def mass_fuselage(
    fuselage: asb.Fuselage,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    L_over_D: float,
    main_wing: asb.Wing | None,
    *,
    n_cargo_doors: int = 1,
    has_aft_clamshell_door: bool = False,
    landing_gear_mounted_on_fuselage: bool = False,
    use_advanced_composites: bool = False,
) -> float:
    """
    Compute the mass of the fuselage for a cargo/transport aircraft, according to Raymer's
    Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    fuselage : asb.Fuselage
        The fuselage object.
        A fuselage with `symmetric=True` has the wetted area and volume of itself and its mirror image (see
        `Fuselage`): for one body, pass one of `airplane.fuselages`.
    design_mass_TOGW : float
        The design take-off gross weight of the entire airplane [kg].
    ultimate_load_factor : float
        Ultimate load factor of the airplane.
    L_over_D : float
        The lift-to-drag ratio of the airplane in cruise.
    main_wing : asb.Wing | None
        The main wing, or None if the airplane has no main wing.
    n_cargo_doors : int
        The number of cargo doors on the fuselage.
    has_aft_clamshell_door : bool
        Whether or not the fuselage has an aft clamshell door.
    landing_gear_mounted_on_fuselage : bool
        Whether or not the landing gear is mounted on the fuselage.
    use_advanced_composites : bool
        Whether to use advanced composites for the fuselage. If True, the fuselage mass is
        modified accordingly.

    Returns
    -------
    float
        The mass of the fuselage [kg].
    """
    K_door = (1 + (0.06 * n_cargo_doors)) * (1.12 if has_aft_clamshell_door else 1)

    K_lg = 1.12 if landing_gear_mounted_on_fuselage else 1

    fuselage_structural_length = fuselage.length()

    if main_wing is not None:
        K_ws = (
            0.75
            * ((1 + 2 * main_wing.taper_ratio()) / (1 + main_wing.taper_ratio()))
            * (
                main_wing.span()
                / fuselage_structural_length
                * np.tand(main_wing.mean_sweep_angle_deg())
            )
        )
    else:
        K_ws = 0

    return (
        0.3280
        * K_door
        * K_lg
        * (design_mass_TOGW / u.lbm * ultimate_load_factor) ** 0.5
        * (fuselage_structural_length / u.foot) ** 0.25
        * (fuselage.area_wetted() / u.foot**2) ** 0.302
        * (1 + K_ws) ** 0.04
        * L_over_D**0.10  # L/D
        * (advanced_composites["fuselage/nacelle"] if use_advanced_composites else 1)
    ) * u.lbm


@renamed_arguments
def mass_main_landing_gear(
    main_gear_length: float,
    landing_speed: float,
    design_mass_TOGW: float,
    *,
    is_kneeling: bool = False,
    n_gear: float | None = None,
    n_wheels: int = 12,
    n_shock_struts: int = 4,
    use_advanced_composites: bool = False,
    gear_load_factor: float = _TYPICAL_GEAR_LOAD_FACTOR,
) -> float:
    """
    Compute the mass of the main landing gear for a cargo/transport aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    main_gear_length : float
        Length of the main landing gear [m].
    landing_speed : float
        Landing speed [m/s].
    design_mass_TOGW : float
        The design take-off gross weight of the entire airplane [kg].
    is_kneeling : bool
        Whether the main landing gear is capable of kneeling.
    n_gear : float | None
        Deprecated: the name of `gear_load_factor` before version 5.0, which said that it was the
        number of gears. If given, it is the gear load factor, with a `DeprecationWarning`; given
        together with `gear_load_factor`, even 3, it raises a `TypeError`.
    n_wheels : int
        Number of wheels in total on the main landing gear.
    n_shock_struts : int
        Number of shock struts.
    use_advanced_composites : bool
        Whether to use advanced composites for the landing gear. If True, the landing gear mass
        is modified accordingly.
    gear_load_factor : float
        Limit load factor of the landing gear at touchdown [-]. Raymer's equations multiply it by
        1.5 to get the ultimate landing load factor. By default, his typical value of 3, for light
        airplanes and transports.

    Returns
    -------
    float
        Mass of the main landing gear [kg].
    """

    K_mp = 1.126 if is_kneeling else 1

    gear_load_factor = _gear_load_factor("mass_main_landing_gear()", n_gear, gear_load_factor)

    ultimate_landing_load_factor = gear_load_factor * 1.5

    return (
        0.0106
        * K_mp  # non-kneeling LG
        * (design_mass_TOGW / u.lbm) ** 0.888
        * ultimate_landing_load_factor**0.25
        * (main_gear_length / u.inch) ** 0.4
        * n_wheels**0.321
        * n_shock_struts**-0.5
        * (landing_speed / u.knot) ** 0.1
        * (advanced_composites["landing_gear"] if use_advanced_composites else 1)
    ) * u.lbm


@renamed_arguments
def mass_nose_landing_gear(
    nose_gear_length: float,
    design_mass_TOGW: float,
    *,
    is_kneeling: bool = False,
    n_gear: float | None = None,
    n_wheels: int = 2,
    use_advanced_composites: bool = False,
    gear_load_factor: float = _TYPICAL_GEAR_LOAD_FACTOR,
) -> float:
    """
    Compute the mass of the nose landing gear for a cargo/transport aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    nose_gear_length : float
        Length of nose landing gear when fully-extended [m].
    design_mass_TOGW : float
        The design take-off gross weight of the entire airplane [kg].
    is_kneeling : bool
        Whether the nose landing gear is capable of kneeling.
    n_gear : float | None
        Deprecated: the name of `gear_load_factor` before version 5.0, which said that it was the
        number of gears. If given, it is the gear load factor, with a `DeprecationWarning`; given
        together with `gear_load_factor`, even 3, it raises a `TypeError`.
    n_wheels : int
        Number of wheels in total on the nose landing gear.
    use_advanced_composites : bool
        Whether to use advanced composites for the landing gear. If True, the landing gear mass
        is modified accordingly.
    gear_load_factor : float
        Limit load factor of the landing gear at touchdown [-]. Raymer's equations multiply it by
        1.5 to get the ultimate landing load factor. By default, his typical value of 3, for light
        airplanes and transports.

    Returns
    -------
    float
        Mass of nose landing gear [kg].
    """
    K_np = 1.15 if is_kneeling else 1

    gear_load_factor = _gear_load_factor("mass_nose_landing_gear()", n_gear, gear_load_factor)

    ultimate_landing_load_factor = gear_load_factor * 1.5

    return (
        0.032
        * K_np
        * (design_mass_TOGW / u.lbm) ** 0.646
        * ultimate_landing_load_factor**0.2
        * (nose_gear_length / u.inch) ** 0.5
        * n_wheels**0.45
        * (advanced_composites["landing_gear"] if use_advanced_composites else 1)
    ) * u.lbm


@renamed_arguments
def mass_nacelles(
    nacelle_length: float,
    nacelle_width: float,
    nacelle_height: float,
    ultimate_load_factor: float,
    mass_per_engine: float,
    n_engines: int,
    *,
    is_pylon_mounted: bool = False,
    engines_have_propellers: bool = False,
    engines_have_thrust_reversers: bool = False,
    use_advanced_composites: bool = False,
) -> float:
    """
    Compute the mass of the nacelles for a cargo/transport aircraft, according to Raymer's
    Aircraft Design: A Conceptual Approach. Excludes the engine itself and immediate engine
    peripherals.

    Parameters
    ----------
    nacelle_length : float
        Length of the nacelle, front to back [m].
    nacelle_width : float
        Width of the nacelle [m].
    nacelle_height : float
        Height of the nacelle, top to bottom [m].
    ultimate_load_factor : float
        Ultimate load factor of the aircraft.
    mass_per_engine : float
        Mass of the engine itself [kg].
    n_engines : int
        Number of engines.
    is_pylon_mounted : bool
        Whether the engine is pylon-mounted or not.
    engines_have_propellers : bool
        Whether the engines have propellers or not (e.g., a jet).
    engines_have_thrust_reversers : bool
        Whether the engines have thrust reversers or not.
    use_advanced_composites : bool
        Whether to use advanced composites for the nacelles. If True, the nacelles mass is
        modified accordingly.

    Returns
    -------
    float
        Mass of the nacelles [kg].
    """
    K_ng = 1.017 if is_pylon_mounted else 1

    K_p = 1.4 if engines_have_propellers else 1
    K_tr = 1.18 if engines_have_thrust_reversers else 1

    mass_per_engine_with_contents = np.softmax(
        (2.331 * (mass_per_engine / u.lbm) ** 0.901) * K_p * K_tr * u.lbm,
        mass_per_engine,
        hardness=10 / mass_per_engine,
    )

    nacelle_wetted_area = 2 * nacelle_length * (nacelle_width + nacelle_height)

    return (
        0.6724
        * K_ng
        * (nacelle_length / u.foot) ** 0.10
        * (nacelle_width / u.foot) ** 0.294
        * (ultimate_load_factor) ** 0.119
        * (mass_per_engine_with_contents / u.lbm) ** 0.611
        * (n_engines) ** 0.984
        * (nacelle_wetted_area / u.foot**2) ** 0.224
        * (advanced_composites["fuselage/nacelle"] if use_advanced_composites else 1)
    ) * u.lbm


def mass_engine_controls(
    n_engines: int,
    cockpit_to_engine_length: float,
) -> float:
    """
    Compute the mass of the engine controls for a cargo/transport aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    n_engines : int
        The number of engines in the aircraft.
    cockpit_to_engine_length : float
        The distance from the cockpit to the engine [m].

    Returns
    -------
    float
        The mass of the engine controls [kg].
    """
    return (
        5 * n_engines + 0.80 * (cockpit_to_engine_length / u.foot) * n_engines
    ) * u.lbm


def mass_starter(
    n_engines: int,
    mass_per_engine: float,
) -> float:
    """
    Compute the mass of the engine starter for a cargo/transport aircraft, according to Raymer's
    Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    n_engines : int
        The number of engines in the aircraft.
    mass_per_engine : float
        The mass of the engine [kg].

    Returns
    -------
    float
        The mass of the engine starter [kg].
    """
    return (49.19 * (mass_per_engine / u.lbm * n_engines / 1000) ** 0.541) * u.lbm


@renamed_arguments
def mass_fuel_system(
    fuel_volume: float,
    n_tanks: int,
    *,
    fraction_in_integral_tanks: float = 0.5,
) -> float:
    """
    Compute the mass of the fuel system (e.g., tanks, pumps, but not the fuel itself) for a
    cargo/transport aircraft, according to Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    fuel_volume : float
        The volume of fuel in the aircraft [m^3].
    n_tanks : int
        The number of fuel tanks in the aircraft.
    fraction_in_integral_tanks : float
        The fraction of the fuel volume that is in integral tanks, as opposed to protected
        tanks.

    Returns
    -------
    float
        The mass of the fuel system [kg].
    """

    fraction_in_protected_tanks = 1 - fraction_in_integral_tanks
    return (
        2.405
        * (fuel_volume / u.gallon) ** 0.606
        * (1 + fraction_in_integral_tanks) ** -1
        * (1 + fraction_in_protected_tanks)
        * n_tanks**0.5
    ) * u.lbm


def _n_functions_performed_by_controls(airplane: asb.Airplane) -> int:
    """
    Count how many functions the control surfaces perform (e.g., aileron, elevator, flap, rudder).

    If the airplane has no `ControlSurface` objects, assumes these four.
    """
    n_functions = sum(len(wing.get_control_surface_names()) for wing in airplane.wings)
    return n_functions if n_functions > 0 else 4


@renamed_arguments
def mass_flight_controls(
    airplane: asb.Airplane,
    aircraft_Iyy: float,
    *,
    fraction_of_mechanical_controls: int = 0,
) -> float:
    """
    Compute the added mass of the flight control surfaces (and any applicable linkages, in the
    case of mechanical controls) for a cargo/transport aircraft, according to Raymer's Aircraft
    Design: A Conceptual Approach.

    If no wing of the airplane has `ControlSurface` objects, this assumes 4 functions (aileron,
    elevator, rudder, flap; Raymer gives a typical range of 4 to 7), and that the control surfaces
    make up 10% of the area of all wings and tails.

    Parameters
    ----------
    airplane : asb.Airplane
        The airplane to calculate the mass of the flight controls for.
    aircraft_Iyy : float
        The moment of inertia of the aircraft about the y-axis.
    fraction_of_mechanical_controls : int
        The fraction of the flight controls that are mechanical, as opposed to hydraulic.

    Returns
    -------
    float
        The mass of the flight controls [kg].
    """

    ### Compute the control surface area
    if any(_has_control_surfaces(wing) for wing in airplane.wings):
        control_surface_area = sum(
            wing.control_surface_area() for wing in airplane.wings
        )
    else:
        control_surface_area = 0.10 * sum(
            wing.area("planform") for wing in airplane.wings
        )

    return (
        145.9
        * _n_functions_performed_by_controls(airplane) ** 0.554
        * (1 + fraction_of_mechanical_controls) ** -1
        * (control_surface_area / u.foot**2) ** 0.20
        * (aircraft_Iyy / (u.lbm * u.foot**2) * 1e-6) ** 0.07
    ) * u.lbm


def mass_APU(
    mass_APU_uninstalled: float,
):
    """
    Compute the mass of the auxiliary power unit (APU) for a cargo/transport aircraft, according
    to Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    mass_APU_uninstalled : float
        The mass of the APU uninstalled [kg].

    Returns
    -------
    float
        The mass of the APU, as installed [kg].
    """
    return 2.2 * mass_APU_uninstalled


@renamed_arguments
def mass_instruments(
    fuselage: asb.Fuselage,
    main_wing: asb.Wing,
    n_engines: int,
    n_crew: int | float,
    *,
    engine_is_reciprocating: bool = False,
    engine_is_turboprop: bool = False,
):
    """
    Compute the mass of the flight instruments for a cargo/transport aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    fuselage : asb.Fuselage
        The fuselage of the airplane.
    main_wing : asb.Wing
        The main wing of the airplane.
    n_engines : int
        The number of engines on the airplane.
    n_crew : int | float
        The number of crew members on the airplane. Use 0.5 for a UAV.
    engine_is_reciprocating : bool
        Whether the engine is reciprocating.
    engine_is_turboprop : bool
        Whether the engine is a turboprop.

    Returns
    -------
    float
        The mass of the instruments [kg].
    """
    K_r = 1.133 if engine_is_reciprocating else 1

    K_tp = 0.793 if engine_is_turboprop else 1

    return (
        4.509
        * K_r
        * K_tp
        * n_crew**0.541
        * n_engines
        * (fuselage.length() / u.foot + main_wing.span() / u.foot) ** 0.5
    ) * u.lbm


def mass_hydraulics(
    airplane: asb.Airplane,
    fuselage: asb.Fuselage,
    main_wing: "asb.Wing | str",
):
    """
    Compute the mass of the hydraulic system for a cargo/transport aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    If no wing of the airplane has `ControlSurface` objects, this assumes that the controls perform
    4 functions (aileron, elevator, rudder, flap; Raymer gives a typical range of 4 to 7).

    Parameters
    ----------
    airplane : asb.Airplane
        The airplane to calculate the mass of the hydraulic system for.
    fuselage : asb.Fuselage
        The fuselage of the airplane.
    main_wing : asb.Wing | str
        The main wing of the airplane, or its name.

    Returns
    -------
    float
        The mass of the hydraulic system [kg].
    """
    if isinstance(main_wing, str):
        main_wing = airplane.wings[_index_of_wing(airplane.wings, main_wing, "main_wing")]
    return (
        0.2673
        * _n_functions_performed_by_controls(airplane)
        * (fuselage.length() / u.foot + main_wing.span() / u.foot) ** 0.937
    ) * u.lbm


def mass_electrical(
    system_electrical_power_rating: float,
    electrical_routing_distance: float,
    n_engines: int,
):
    """
    Compute the mass of the electrical system for a cargo/transport aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    system_electrical_power_rating : float
        The total electrical power rating of the aircraft's electrical system [Watts].

        Typical values:

        * Transport airplane: 40,000 - 60,000 W

        * Fighter/bomber airplane: 110,000 - 160,000 W
    electrical_routing_distance : float
        The electrical routing distance, generators to avionics to cockpit [meters].
    n_engines : int
        The number of engines on the aircraft.

    Returns
    -------
    float
        The mass of the electrical system [kg].
    """

    return (
        7.291
        * (system_electrical_power_rating / 1e3) ** 0.782
        * (electrical_routing_distance / u.foot) ** 0.346
        * (n_engines) ** 0.10
    ) * u.lbm


def mass_avionics(
    mass_uninstalled_avionics: float,
):
    """
    Compute the mass of the avionics for a cargo/transport aircraft, according to Raymer's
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
    return (1.73 * (mass_uninstalled_avionics / u.lbm) ** 0.983) * u.lbm


def mass_furnishings(
    n_crew: int | float,
    mass_cargo: float,
    fuselage: asb.Fuselage,
):
    """
    Compute the mass of the furnishings for a cargo/transport aircraft, according to Raymer's
    Aircraft Design: A Conceptual Approach. Does not include cargo handling gear or seats.

    Parameters
    ----------
    n_crew : int | float
        The number of crew members on the airplane. Use 0.5 for a UAV.
    mass_cargo : float
        The mass of the cargo [kg].
    fuselage : asb.Fuselage
        The fuselage of the airplane.
        A fuselage with `symmetric=True` has the wetted area and volume of itself and its mirror image (see
        `Fuselage`): for one body, pass one of `airplane.fuselages`.

    Returns
    -------
    float
        The mass of the furnishings [kg].
    """
    return (
        0.0577
        * n_crew**0.1
        * (mass_cargo / u.lbm) ** 0.393
        * (fuselage.area_wetted() / u.foot**2) ** 0.75
    ) * u.lbm


def mass_air_conditioning(
    n_crew: int,
    n_pax: int,
    volume_pressurized: float,
    mass_uninstalled_avionics: float,
):
    """
    Compute the mass of the air conditioning system for a cargo/transport aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    n_crew : int
        The number of crew members on the airplane.
    n_pax : int
        The number of passengers on the airplane.
    volume_pressurized : float
        The volume of the pressurized cabin [meters^3].
    mass_uninstalled_avionics : float
        The mass of the avionics, before installation [kg].

    Returns
    -------
    float
        The mass of the air conditioning system [kg].
    """
    return (
        62.36
        * (n_crew + n_pax) ** 0.25
        * (volume_pressurized / u.foot**3 / 1e3) ** 0.604
        * (mass_uninstalled_avionics / u.lbm) ** 0.10
    ) * u.lbm


def mass_anti_ice(
    design_mass_TOGW: float,
):
    """
    Compute the mass of the anti-ice system for a cargo/transport aircraft, according to
    Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    design_mass_TOGW : float
        The design takeoff gross weight of the entire airplane [kg].

    Returns
    -------
    float
        The mass of the anti-ice system [kg].
    """
    return 0.002 * design_mass_TOGW


def mass_handling_gear(
    design_mass_TOGW: float,
):
    """
    Compute the mass of the handling gear for a cargo/transport aircraft, according to Raymer's
    Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    design_mass_TOGW : float
        The design takeoff gross weight of the entire airplane [kg].

    Returns
    -------
    float
        The mass of the handling gear [kg].
    """
    return 3e-4 * design_mass_TOGW


def mass_military_cargo_handling_system(
    cargo_floor_area: float,
):
    """
    Compute the mass of the military cargo handling system for a cargo/transport aircraft,
    according to Raymer's Aircraft Design: A Conceptual Approach.

    Parameters
    ----------
    cargo_floor_area : float
        The floor area of the cargo compartment [meters^2].

    Returns
    -------
    float
        The mass of the military cargo handling system [kg].
    """
    return (2.4 * (cargo_floor_area / u.foot**2)) * u.lbm
