import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox._renamed import module_getattr, renamed_arguments
from aerosandbox.common import _inputs_left_out, _Results
import aerosandbox.tools.units as u
from typing import Any, Literal, overload


# From Torenbeek: "Synthesis of Subsonic Airplane Design", 1976, Delft University Press
# Chapter 8: "Airplane Weight and Balance"


def _flap_area(wing: asb.Wing) -> float:
    """
    The area of a wing's trailing-edge flaps: of its control surfaces at the trailing edge that deflect alike on both
    sides, as in `Wing.control_surface_area()`, but without those that deflect oppositely, as ailerons, and without
    slats and other surfaces at the leading edge.
    """
    areas = wing.area(include_centerline_distance=False, per_section=True)
    area = 0.0
    for xsec, section_area in zip(wing.xsecs[:-1], areas):
        for surface in xsec.control_surfaces:
            if surface.symmetric and surface.trailing_edge:
                area += np.maximum(1 - surface.hinge_point, 0) * section_area
    return 2 * area if wing.symmetric else area


@renamed_arguments
def mass_wing_simple(
    wing: asb.Wing,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    suspended_mass: float,
    *,
    main_gear_mounted_to_wing: bool = True,
) -> float:
    """
    Compute the mass of a wing of an aircraft, according to Torenbeek's "Synthesis of Subsonic
    Airplane Design".

    This is the simple version of the wing weight model, which is found in:
    Section 8.4: Weight Prediction Data and Methods
    8.4.1: Airframe Structure
    Eq. 8-12

    A more detailed version of the wing weight model is available in the `mass_wing()` function
    in this same module.

    Parameters
    ----------
    wing : asb.Wing
        The wing object. Should be an AeroSandbox Wing object.
    design_mass_TOGW : float
        The design takeoff gross weight of the entire aircraft [kg].
    ultimate_load_factor : float
        The ultimate load factor of the aircraft. 1.5x the limit load factor.
    suspended_mass : float
        The mass of the aircraft that is suspended from the wing [kg].
    main_gear_mounted_to_wing : bool
        Whether the main gear is mounted to the wing structure.

    Returns
    -------
    float
        The total mass of the wing [kg].
    """

    k_w = np.blend((design_mass_TOGW - 5670) / 2000, 6.67e-3, 4.90e-3)

    span = wing.span() / np.cosd(wing.mean_sweep_angle_deg(x_nondim=0.5))

    wing_root_thickness = wing.xsecs[0].airfoil.max_thickness() * wing.xsecs[0].chord

    return suspended_mass * (
        k_w
        * span**0.75
        * (1 + (1.905 / span) ** 0.5)
        * ultimate_load_factor**0.55
        * ((span / wing_root_thickness) / (suspended_mass / wing.area())) ** 0.30
        * (1 if main_gear_mounted_to_wing else 0.95)
    )


@renamed_arguments
def mass_wing_high_lift_devices(
    wing: asb.Wing,
    max_airspeed_for_flaps: float,
    *,
    flap_deflection_angle_deg: float = 30,
    k_f1: float = 1.0,
    k_f2: float = 1.0,
    flap_area: float | None = None,
) -> float:
    """
    Estimate the weight of the high-lift devices on an airplane wing.

    Uses Torenbeek's method, which is based on multiple factors like wing design and flap
    deflection.

    Parameters
    ----------
    wing : asb.Wing
        An instance of AeroSandbox's Wing class.
    max_airspeed_for_flaps : float
        The maximum airspeed at which the flaps can be deployed [m/s].
    flap_deflection_angle_deg : float
        The angle to which the flaps can be deflected [deg]. Default value is 30 degrees.
    k_f1 : float
        Configuration factor 1, with values:

        * 1.0 for single-slotted; double-slotted, fixed hinge

        * 1.15 for double-slotted, 4-bar movement; single-slotted Fowler

        * 1.3 for double-slotted Fowler

        * 1.45 for triple-slotted Fowler
    k_f2 : float
        Configuration factor 2, with values:

        * 1.0 for slotted flaps with fixed vanes

        * 1.25 for double-slotted flaps with "variable geometry", i.e., extending
          flaps with separately moving vanes or auxiliary flaps
    flap_area : float | None
        The area of the trailing-edge flaps [m^2], of both sides. If None, that of the wing's
        control surfaces at the trailing edge that deflect alike on both sides (`symmetric=True`),
        without those that deflect oppositely, as ailerons. Slats and other leading-edge devices
        are not counted, nor given a mass here.

    Returns
    -------
    float
        Mass of the wing's high-lift system only [kg].
    """
    S_flaps = _flap_area(wing) if flap_area is None else flap_area

    # Wing span
    span = wing.span()

    # Sweep at 50% chord
    sweep_half_chord = wing.mean_sweep_angle_deg(x_nondim=0.5)
    cos_sweep_half_chord = np.cosd(sweep_half_chord)

    # span_structural is the "structural" wing span, which takes into account the wing's sweep angle.
    span_structural = span / cos_sweep_half_chord

    # Airfoil thickness over chord ratio at root
    root_t_over_c = wing.xsecs[0].airfoil.max_thickness()

    # Torenbeek Eq. C-10
    k_f = k_f1 * k_f2

    # S_f * (S_f * b)^(3/16), as a product of powers: without flaps, its derivatives by the span are 0, where those of
    # the power of the product would be 0 * infinity
    mass_trailing_edge_flaps = (
        2.706
        * k_f
        * S_flaps ** (19 / 16)
        * span_structural ** (3 / 16)
        * (
            (max_airspeed_for_flaps / 100) ** 2
            * np.sind(flap_deflection_angle_deg)
            * np.cosd(wing.mean_sweep_angle_deg(x_nondim=1))
            / root_t_over_c
        )
        ** (3 / 4)
    )

    mass_leading_edge_devices = 0

    mass_high_lift_devices = mass_trailing_edge_flaps + mass_leading_edge_devices

    return mass_high_lift_devices


@overload
def mass_wing_basic_structure(
    wing: asb.Wing,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    suspended_mass: float,
    never_exceed_airspeed: float,
    *,
    main_gear_mounted_to_wing: bool = True,
    strut_y_location: float | None = None,
    k_e: float = 0.95,
    return_dict: Literal[False] = False,
) -> float: ...


@overload
def mass_wing_basic_structure(
    wing: asb.Wing,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    suspended_mass: float,
    never_exceed_airspeed: float,
    *,
    main_gear_mounted_to_wing: bool = True,
    strut_y_location: float | None = None,
    k_e: float = 0.95,
    return_dict: Literal[True],
) -> dict[str, Any]: ...


@overload
def mass_wing_basic_structure(
    wing: asb.Wing,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    suspended_mass: float,
    never_exceed_airspeed: float,
    *,
    main_gear_mounted_to_wing: bool = True,
    strut_y_location: float | None = None,
    k_e: float = 0.95,
    return_dict: bool = False,
) -> float | dict[str, Any]: ...


@renamed_arguments
def mass_wing_basic_structure(
    wing: asb.Wing,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    suspended_mass: float,
    never_exceed_airspeed: float,
    *,
    main_gear_mounted_to_wing: bool = True,
    strut_y_location: float | None = None,
    k_e: float = 0.95,
    return_dict: bool = False,
) -> float | dict[str, Any]:
    """
    Compute the mass of the basic structure of the wing of an aircraft, according to
    Torenbeek's "Synthesis of Subsonic Airplane Design", 1976, Appendix C: "Prediction
    of Wing Structural Weight". This is the basic wing structure without movables like spoilers,
    high-lift devices, etc.

    Likely more accurate than the Raymer wing weight models.

    Parameters
    ----------
    wing : asb.Wing
        The wing object.
    design_mass_TOGW : float
        The design takeoff gross weight of the entire aircraft [kg].
    ultimate_load_factor : float
        The ultimate load factor of the aircraft [-]. 1.5x the limit load factor.
    suspended_mass : float
        The mass of the aircraft that is suspended from the wing [kg]. It should exclude any
        wing attachments that are not part of the wing structure.
    never_exceed_airspeed : float
        The never-exceed airspeed of the aircraft [m/s]. Used for flutter calculations.
    main_gear_mounted_to_wing : bool
        Whether the main gear is mounted to the wing structure. Boolean.
    strut_y_location : float | None
        The spanwise-location of the strut (if any), as measured from the wing root [meters].
        If None, it is assumed that there is no strut (i.e., the wing is a cantilever beam).
        Torenbeek's factor on the bending moment, 1 - (2 y / b)^2, gives less mass the farther out
        the strut is, and none at the tip; a strut at the tip or beyond raises an error.
    k_e : float
        Represents weight knockdowns due to bending moment relief from engines mounted in front
        of the elastic axis. See Torenbeek unlabeled equations, between C-3 and C-4.

        * k_e = 1.0 if engines are not wing mounted,

        * k_e = 0.95 (default) two wing mounted engines in front of the elastic axis and

        * k_e = 0.90 four wing-mounted engines in front of the elastic axis
    return_dict : bool
        Whether to return a dictionary of all the intermediate values, or just the final mass.
        Defaults to False, which returns just the final mass [kg].

    Returns
    -------
    float | dict[str, float]
        If return_dict is False (default), returns a single value: the mass of the basic
        wing [kg]. If return_dict is True, returns a dictionary of all the intermediate values.
    """

    # Wing span
    span = wing.span()

    # Sweep at 50% chord
    sweep_half_chord = wing.mean_sweep_angle_deg(x_nondim=0.5)
    cos_sweep_half_chord = np.cosd(sweep_half_chord)

    # Structural wing span
    span_structural = span / cos_sweep_half_chord

    # Airfoil thickness over chord ratio at root
    root_t_over_c = wing.xsecs[0].airfoil.max_thickness()

    # Torenbeek Eq. C-2
    # `k_no` represents penalties due to skin joints, non-tapered skin, minimum gauge, etc.
    k_no = 1 + (1.905 / span_structural) ** 0.5

    # Torenbeek Eq. C-3
    # `k_lambda` represents penalties due to taper ratio
    k_lambda = (1 + wing.taper_ratio()) ** 0.4

    # `k_uc` represents weight knockdowns due to undercarriage.
    k_uc = 1 if main_gear_mounted_to_wing else 0.95

    # Torenbeek Eq. C-4
    # `k_st` represents weight excrescence due to structural stiffness against flutter.
    k_st = (
        1
        + 9.06e-4
        * (
            (span * np.cosd(wing.mean_sweep_angle_deg(x_nondim=0))) ** 3
            / design_mass_TOGW
        )
        * (never_exceed_airspeed / 100 / root_t_over_c) ** 2
        * cos_sweep_half_chord
    )

    # Torenbeek Eq. C-5
    # `k_b` represents weight knockdowns due to bending moment relief from strut location.
    if strut_y_location is None:
        k_b = 1
    else:
        semispan = wing.span() / 2
        if np.is_number([strut_y_location, semispan]) and not np.all((0 <= strut_y_location) & (strut_y_location < semispan)):
            raise ValueError(
                f"`strut_y_location` must be between the root and the tip, at {semispan:.6g} m, not {strut_y_location!r}."
            )
        k_b = 1 - (strut_y_location / semispan) ** 2

    ### Use all the above to compute the basic wing structural mass
    mass_wing_basic = (
        4.58e-3
        * k_no
        * k_lambda
        * k_e
        * k_uc
        * k_st
        * (k_b * ultimate_load_factor * (0.8 * suspended_mass + 0.2 * design_mass_TOGW))
        ** 0.55
        * span**1.675
        * root_t_over_c**-0.45
        * cos_sweep_half_chord**-1.325
    )

    if return_dict:
        return _BasicStructureMasses(
            span=span, cos_sweep_half_chord=cos_sweep_half_chord, span_structural=span_structural,
            root_t_over_c=root_t_over_c, k_no=k_no, k_lambda=k_lambda, k_uc=k_uc, k_st=k_st, k_b=k_b,
            mass_wing_basic=mass_wing_basic,
        )  # fmt: skip
    else:
        return mass_wing_basic


class _BasicStructureMasses(_Results):
    """The results of `mass_wing_basic_structure(return_dict=True)`: before version 5, all of its local variables."""

    _guide = ""
    _old_keys = {
        "sweep_half_chord": "left out, as it is in degrees: use `wing.mean_sweep_angle_deg(x_nondim=0.5)`, or the key "
        "'cos_sweep_half_chord'"
    } | _inputs_left_out(
        "wing", "design_mass_TOGW", "ultimate_load_factor", "suspended_mass", "never_exceed_airspeed",
        "main_gear_mounted_to_wing", "strut_y_location", "k_e", "return_dict",
    )  # fmt: skip


def mass_wing_spoilers_and_speedbrakes(wing: asb.Wing, mass_basic_wing: float) -> float:
    """
    Estimate the weight of the spoilers and speedbrakes according to Torenbeek's "Synthesis of
    Subsonic Airplane Design", 1976, Appendix C: "Prediction of Wing Structural Weight".

    N.B. the weight is coming out unrealistic and approx. 20-30% of the weight of the wing.
    This needs a correction. It uses normally the 12.2 kg/m^2 wing area.

    N.B. the weight estimation using the 12.2 kg/m^2 figure comes out too high if using
    the wing as a referenced area. Reduced to 1.5% of the basic wing mass.

    Parameters
    ----------
    wing : asb.Wing
        An instance of AeroSandbox's Wing class.
    mass_basic_wing : float
        The basic weight of the wing (without spoilers, speedbrakes, flaps, slats) [kg].

    Returns
    -------
    float
        The mass of the spoilers and speed brakes only [kg].
    """
    # mass_spoilers_and_speedbrakes = np.softmax(
    #                                            12.2 * wing.area(),
    #                                            0.015 * mass_basic_wing
    #                                            )

    mass_spoilers_and_speedbrakes = 0.015 * mass_basic_wing

    return mass_spoilers_and_speedbrakes


@overload
def mass_wing(
    wing: asb.Wing,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    suspended_mass: float,
    never_exceed_airspeed: float,
    max_airspeed_for_flaps: float,
    *,
    main_gear_mounted_to_wing: bool = True,
    flap_deflection_angle_deg: float = 30,
    flap_area: float | None = None,
    k_f1: float = 1.0,
    k_f2: float = 1.0,
    strut_y_location: float | None = None,
    return_dict: Literal[False] = False,
    k_e: float = 0.95,
) -> float: ...


@overload
def mass_wing(
    wing: asb.Wing,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    suspended_mass: float,
    never_exceed_airspeed: float,
    max_airspeed_for_flaps: float,
    *,
    main_gear_mounted_to_wing: bool = True,
    flap_deflection_angle_deg: float = 30,
    flap_area: float | None = None,
    k_f1: float = 1.0,
    k_f2: float = 1.0,
    strut_y_location: float | None = None,
    return_dict: Literal[True],
    k_e: float = 0.95,
) -> dict[str, Any]: ...


@overload
def mass_wing(
    wing: asb.Wing,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    suspended_mass: float,
    never_exceed_airspeed: float,
    max_airspeed_for_flaps: float,
    *,
    main_gear_mounted_to_wing: bool = True,
    flap_deflection_angle_deg: float = 30,
    flap_area: float | None = None,
    k_f1: float = 1.0,
    k_f2: float = 1.0,
    strut_y_location: float | None = None,
    return_dict: bool = False,
    k_e: float = 0.95,
) -> float | dict[str, Any]: ...


@renamed_arguments
def mass_wing(
    wing: asb.Wing,
    design_mass_TOGW: float,
    ultimate_load_factor: float,
    suspended_mass: float,
    never_exceed_airspeed: float,
    max_airspeed_for_flaps: float,
    *,
    main_gear_mounted_to_wing: bool = True,
    flap_deflection_angle_deg: float = 30,
    flap_area: float | None = None,
    k_f1: float = 1.0,
    k_f2: float = 1.0,
    strut_y_location: float | None = None,
    return_dict: bool = False,
    k_e: float = 0.95,
) -> float | dict[str, Any]:
    """
    Compute the mass of a wing of an aircraft, according to Torenbeek's "Synthesis of Subsonic
    Airplane Design", 1976, Appendix C: "Prediction of Wing Structural Weight".

    Likely more accurate than the Raymer wing weight models.

    Parameters
    ----------
    wing : asb.Wing
        The wing object.
    design_mass_TOGW : float
        The design takeoff gross weight of the entire aircraft [kg].
    ultimate_load_factor : float
        The ultimate load factor of the aircraft. 1.5x the limit load factor.
    suspended_mass : float
        The mass of the aircraft that is suspended from the wing [kg].
    never_exceed_airspeed : float
        The never-exceed airspeed of the aircraft [m/s]. Used for flutter calculations.
    max_airspeed_for_flaps : float
        The maximum airspeed at which the flaps are allowed to be deployed [m/s]. In the
        absence of other information, 1.8x stall speed is a good guess.
    main_gear_mounted_to_wing : bool
        Whether the main gear is mounted to the wing structure.
    flap_deflection_angle_deg : float
        The maximum deflection angle of the flaps [deg].
    flap_area : float | None
        The area of the trailing-edge flaps [m^2]; see `mass_wing_high_lift_devices()`. If None,
        that of the wing's control surfaces at the trailing edge that deflect alike on both sides.
    k_f1, k_f2 : float
        Torenbeek's factors for the kind of flaps; see `mass_wing_high_lift_devices()`.
    strut_y_location : float | None
        The spanwise-location of the strut (if any), as measured from the wing root [m]. If None,
        it is assumed that there is no strut (i.e., the wing is a cantilever beam). See
        `mass_wing_basic_structure()`.
    return_dict : bool
        Whether to return a dictionary of all the intermediate values, or just the final mass.
        Defaults to False, which returns just the final mass.
    k_e : float
        Relief of the wing's bending moment by engines in front of the elastic axis: 0.95 (default)
        for two engines on the wing, 0.90 for four, and 1.0 if there are none on the wing.

    Returns
    -------
    float | dict[str, float]
        If return_dict is False (default), returns a single value: the total mass of the
        wing [kg]. If return_dict is True, returns a dictionary of all the intermediate values.
    """

    # High-lift mass estimation
    mass_high_lift_devices = mass_wing_high_lift_devices(
        wing=wing,
        max_airspeed_for_flaps=max_airspeed_for_flaps,
        flap_deflection_angle_deg=flap_deflection_angle_deg,
        k_f1=k_f1,
        k_f2=k_f2,
        flap_area=flap_area,
    )
    # Basic wing structure mass estimation
    mass_basic_wing = mass_wing_basic_structure(
        wing=wing,
        design_mass_TOGW=design_mass_TOGW,
        ultimate_load_factor=ultimate_load_factor,
        suspended_mass=suspended_mass,
        never_exceed_airspeed=never_exceed_airspeed,
        main_gear_mounted_to_wing=main_gear_mounted_to_wing,
        strut_y_location=strut_y_location,
        k_e=k_e,
    )
    # spoilers and speedbrake mass estimation
    mass_spoilers_speedbrakes = mass_wing_spoilers_and_speedbrakes(
        wing=wing, mass_basic_wing=mass_basic_wing
    )

    mass_wing_total = mass_basic_wing + 1.2 * (
        mass_high_lift_devices + mass_spoilers_speedbrakes
    )

    if return_dict:
        return _WingMasses(
            mass_high_lift_devices=mass_high_lift_devices, mass_basic_wing=mass_basic_wing,
            mass_spoilers_speedbrakes=mass_spoilers_speedbrakes, mass_wing_total=mass_wing_total,
        )
    else:
        return mass_wing_total


class _WingMasses(_Results):
    """The results of `mass_wing(return_dict=True)`, which before version 5 were all of its local variables."""

    _guide = ""
    _old_keys = _inputs_left_out(
        "wing", "design_mass_TOGW", "ultimate_load_factor", "suspended_mass", "never_exceed_airspeed",
        "max_airspeed_for_flaps", "main_gear_mounted_to_wing", "flap_deflection_angle_deg", "strut_y_location",
        "return_dict", "k_e",
    )  # fmt: skip


# def mass_hstab(
#         hstab: asb.Wing,
#         design_mass_TOGW: float,
#         ultimate_load_factor: float,
#         suspended_mass: float,
#         main_gear_mounted_to_wing: bool = True,
# ) -> float:
#
#     k_wt = 0.64


def mass_fuselage_simple(
    fuselage: asb.Fuselage,
    never_exceed_airspeed: float,
    wing_to_tail_distance: float,
):
    """
    Compute the mass of the fuselage, using Torenbeek's simple version of the calculation.

    Source:
    Torenbeek: "Synthesis of Subsonic Airplane Design", 1976
    Section 8.4: Weight Prediction Data and Methods
    8.4.1: Airframe Structure
    Eq. 8-16

    Parameters
    ----------
    fuselage : asb.Fuselage
        The fuselage object. Should be an AeroSandbox Fuselage object.
        A fuselage with `symmetric=True` has the wetted area and volume of itself and its mirror image (see
        `Fuselage`): for one body, pass one of `airplane.fuselages`.
    never_exceed_airspeed : float
        The never-exceed airspeed of the aircraft, in m/s.
    wing_to_tail_distance : float
        The distance from the quarter-chord of the wing to the quarter-chord of the tail,
        in meters.

    Returns
    -------
    float
        The mass of the fuselage, in kg.
    """
    widths = np.array([xsec.width for xsec in fuselage.xsecs])

    max_width = np.softmax(widths, softness=np.mean(widths) * 0.01, axis=0)

    heights = np.array([xsec.height for xsec in fuselage.xsecs])

    max_height = np.softmax(heights, softness=np.mean(heights) * 0.01, axis=0)

    return (
        0.23
        * (never_exceed_airspeed * wing_to_tail_distance / (max_width + max_height))
        ** 0.5
        * fuselage.area_wetted() ** 1.2
    )


def mass_propeller(
    propeller_diameter: float,
    propeller_power: float,
    n_blades: int,
) -> float:
    """
    Compute the mass of a propeller.

    From Torenbeek: "Synthesis of Subsonic Airplane Design", 1976, Delft University Press.
    Table 8-9 (pg. 286, PDF page 306)

    Parameters
    ----------
    propeller_diameter : float
        Propeller diameter, in meters.
    propeller_power : float
        Propeller power, in watts.
    n_blades : int
        Number of propeller blades.

    Returns
    -------
    float
        Propeller mass, in kilograms.
    """
    return (
        0.108
        * (
            (propeller_diameter / u.foot)
            * (propeller_power / u.horsepower)
            * n_blades**0.5
        )
        ** 0.78174
    ) * u.lbm


# Torenbeek's detailed method for the fuselage (Appendix D) is not implemented: 4.x had a `mass_fuselage()` that raised
__getattr__ = module_getattr(
    globals(),
    gone={
        "mass_fuselage": "It always raised `NotImplementedError`: Torenbeek's detailed method (Appendix D) is not "
        "implemented. Use `mass_fuselage_simple()`, his Eq. 8-16, or `raymer_cargo_transport_weights.mass_fuselage()`.",
    },
)
