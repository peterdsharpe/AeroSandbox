"""Mass models of structures, and typical densities of materials."""

from typing import Literal

from aerosandbox.modeling.validity import declare_domain

material_densities = {  # [kg/m^3]
    # Foams. These come in many densities; the comments give the usual range.
    "EPS foam": 20,  # Expanded polystyrene, 11 to 32 [1]
    "XPS foam": 30,  # Extruded polystyrene (e.g., Styrofoam, Depron), 28 to 34 [1]
    "EPP foam": 30,  # Expanded polypropylene, 30 to 120 [2]
    "PVC foam": 60,  # Core of sandwich panels (Divinycell H60); also sold as H45 (48) to H250 [3]
    "balsa": 160,  # [4], 40 to 475 [5]
    # Laminates with epoxy, with 60% fibers by volume (50% for glass fabric) [6]. Laminates made by
    # hand contain more resin, and are typically 10% to 20% lighter.
    "carbon laminate": 1600,
    "glass laminate": 1900,
    "aramid laminate": 1400,  # E.g., Kevlar
    # Plastics for 3D printing, for solid parts. With infill, use the printed fraction of this for the
    # inside, and the thickness of the walls times this as the areal density of the skin.
    "PLA": 1240,  # [7]
    "PLA, foaming": 440,  # Fully foamed (LW-PLA), 403 to 476; it is 1210 to 1430 unfoamed [8]
    "PETG": 1270,  # [7]
    "ABS": 1070,  # 1060 to 1080 [9]
    "nylon 12": 1010,  # [10]
    # Metals, as their nominal densities in MIL-HDBK-5J [13], in lb/in^3: 0.100, 0.098, 0.101, 0.283, 0.286 and 0.160
    "aluminum 2024": 2770,
    "aluminum 6061": 2710,
    "aluminum 7075": 2800,
    "steel 4130": 7830,  # Chromoly steel, as for welded tubes
    "stainless steel 304": 7920,
    "titanium Ti-6Al-4V": 4430,
}
"""
Typical densities of materials [kg/m^3], for the `mass_properties()` of wings and fuselages.

Real materials vary, so weigh a sample. The comments in the source code give ranges and sources.
"""

material_areal_densities = {  # [kg/m^2], for one side
    "Mylar film": 0.0154,  # About 11 micrometers thick, on human-powered aircraft [11]
    "MonoKote film": 0.061,  # Heat-shrink covering film for model aircraft, 0.2 oz/ft^2 [12]
}
"""
Typical masses per area of covering films [kg/m^2], for one side of a wing.

For a laminate, use its density times its thickness: 0.1 mm of glass laminate has 0.19 kg/m^2.
"""

"""
Sources:

[1] Wikipedia, "Polystyrene", sections on expanded and extruded polystyrene.
[2] JSP, "ARPRO: Static compressive properties"; the range of densities with data.
[3] Diab, "Divinycell H technical data", 2022; nominal densities.
[4] US Forest Service, "Wood Handbook", FPL-GTR-190, 2010, Table 5-5a; the specific gravity.
[5] Wikipedia, "Ochroma pyramidale".
[6] Performance Composites Ltd., "Mechanical Properties of Carbon Fibre Composite Materials".
[7] Prusa Polymers, technical data sheets of Prusament PLA and Prusament PETG, 2022 (ISO 1183).
[8] colorFabb, specification of LW-PLA.
[9] Wikipedia, "Acrylonitrile butadiene styrene".
[10] Wikipedia, "Nylon 12".
[11] Juan Cruz's correlation for the covering in `mass_hpa_wing()`, 0.0308 kg/m^2 for both sides.
     The thickness is for a polyester film with 1390 kg/m^3.
[12] The value that `mass_surface_balsa_monokote_cf()` uses. No data sheet was found for it.
[13] Department of Defense, "Metallic Materials and Elements for Aerospace Vehicle Structures", MIL-HDBK-5J, 2003; the
     tables of the properties of each alloy (2024, 6061, 7075, 4130, 301 to 304, Ti-6Al-4V).
"""


def mass_hpa_wing(
    span,
    chord,
    vehicle_mass,
    n_ribs,  # You should optimize on this, there's a trade between rib weight and LE sheeting weight!
    n_wing_sections=1,  # defaults to a single-section wing (be careful: can you disassemble/transport this?)
    ultimate_load_factor=1.75,  # default taken from Daedalus design
    type: Literal["cantilevered", "one-wire", "multi-wire"] = "cantilevered",
    t_over_c=0.128,  # default from DAE11
    include_spar=True,
    # Should we include the mass of the spar? Useful if you want to do your own primary structure calculations.
):
    """
    Find the mass of the wing structure of a human-powered airplane, by default at the ultimate load factor (1.75) and
    thickness (12.8%) of Daedalus.

    Juan Cruz's correlations for the wings of Daedalus, in http://journals.sfu.ca/ts/index.php/ts/article/viewFile/760/718.
    For other kinds of airplanes, use the weight correlations of `library.weights`.

    Parameters
    ----------
    span
        Wing span [m].
    chord
        Wing mean chord [m].
    vehicle_mass
        Aircraft gross weight [kg].
    n_ribs
        Number of ribs in the wing.
    n_wing_sections
        Number of wing sections or panels (for disassembly?).
    ultimate_load_factor
        Ultimate load factor [unitless]. The default, 1.75, is that of Daedalus.
    type
        Type of bracing: "cantilevered", "one-wire", "multi-wire".
    t_over_c
        Wing airfoil thickness-to-chord ratio.
    include_spar : bool
        Should we include the mass of the spar? Useful if you want to do your own primary
        structure calculations.

    Returns
    -------
    float
        Wing structure mass [kg].
    """
    ### Primary structure
    if include_spar:
        if type == "cantilevered":
            mass_primary_spar = (span * 1.17e-1 + span**2 * 1.10e-2) * (
                1 + (ultimate_load_factor * vehicle_mass / 100 - 2) / 4
            )
        elif type == "one-wire":
            mass_primary_spar = (span * 3.10e-2 + span**2 * 7.56e-3) * (
                1 + (ultimate_load_factor * vehicle_mass / 100 - 2) / 4
            )
        elif type == "multi-wire":
            mass_primary_spar = (span * 1.35e-1 + span**2 * 1.68e-3) * (
                1 + (ultimate_load_factor * vehicle_mass / 100 - 2) / 4
            )
        else:
            raise ValueError("Bad input for 'type'!")

        mass_primary = (
            mass_primary_spar * (11382.3 / 9222.2)
        )  # accounts for rear spar, struts, fittings, kevlar x-bracing, and wing-fuselage mounts
    else:
        mass_primary = 0

    ### Secondary structure
    ratio_of_rib_spacing_to_chord = (span / n_ribs) / chord
    n_end_ribs = 2 * n_wing_sections - 2
    area = span * chord

    # Rib mass
    W_wr = n_ribs * (chord**2 * t_over_c * 5.50e-2 + chord * 1.91e-3)

    # End rib mass
    W_wer = n_end_ribs * (chord**2 * t_over_c * 6.62e-1 + chord * 6.57e-3)

    # LE sheeting mass
    W_wLE = 0.456 * (area**2 * ratio_of_rib_spacing_to_chord ** (4 / 3) / span)

    # TE mass
    W_wTE = span * 2.77e-2

    # Covering
    W_wc = area * 3.08e-2

    mass_secondary = W_wr + W_wer + W_wLE + W_wTE + W_wc

    return mass_primary + mass_secondary


def mass_wing_spar(
    span,
    mass_supported,
    ultimate_load_factor=1.75,  # default taken from Daedalus design
    n_booms=1,
):
    r"""
    Find the mass of the spar of a solar or human-powered airplane, by default at Daedalus's ultimate load factor, 1.75.

    A fit to optimized tube spars of such airplanes, with one or more booms. For another kind of airplane, give its
    `ultimate_load_factor` (1.5 times the limit load factor, such as 1.5 * 3.8 = 5.7 for a normal-category airplane of
    FAR 23), or use the weight correlations of `library.weights`, which fit such airplanes. The data have spans of 3 to
    120 m and 5 to 3000 kg of `mass_supported * ultimate_load_factor`, which `OptiSol.validity_report()` checks: a twin
    of 2600 kg is outside of them already at the default load factor (4550 kg). Within this range, R^2 > 0.995 for all
    fits.

    Source: `AeroSandbox/studies/MultiBoomSparMass_v2`

    Assumptions:

    * Elliptical lift distribution

    * Constraint that local wing dihedral/anhedral angle must not exceed 10 degrees anywhere
      in the ultimate load case.

    * If multi-boom, assumes roughly static-aerostructurally-optimal placement of the outer
      booms and equal boom weights.

    Parameters
    ----------
    span
        Wing span [m].
    mass_supported
        Total mass of all fuselages + tails.
    ultimate_load_factor
        Ultimate load factor. The default, 1.75, is that of Daedalus, a human-powered airplane.
    n_booms
        Number of booms on the design. Can be 1, 2, or 3. Assumes optimal placement of the
        outer booms.

    Returns
    -------
    float
        Mass of the wing spar [kg].
    """
    if n_booms == 1:
        c = 20.7100792220283090
        span_exp = 1.6155586404697364
        mass_exp = 0.3779456295164249
    elif n_booms == 2:
        c = 12.3247625359796285
        span_exp = 1.5670343007798109
        mass_exp = 0.4342199756794465
    elif n_booms == 3:
        c = 10.0864141678007844
        span_exp = 1.5614086940653213
        mass_exp = 0.4377206254456823
    else:
        raise ValueError("Bad value of n_booms!")

    mass_eff = mass_supported * ultimate_load_factor  # The data's mass, which the ultimate load lifts
    declare_domain(
        "mass_wing_spar",
        {"span": (span, 3, 120), "mass_supported * ultimate_load_factor": (mass_eff, 5, 3000)},
        source="The data of its fit, `AeroSandbox/studies/MultiBoomSparMass_v2`",
    )

    spar_mass = c * (span / 40) ** span_exp * (mass_eff / 300) ** mass_exp

    return spar_mass


def mass_hpa_stabilizer(
    span,
    chord,
    dynamic_pressure_at_manuever_speed,
    n_ribs,  # You should optimize on this, there's a trade between rib weight and LE sheeting weight!
    t_over_c=0.128,  # default from DAE11
    include_spar=True,
    # Should we include the mass of the spar? Useful if you want to do your own primary structure calculations.
):
    """
    Find the mass of a stabilizer structure of a human powered aircraft (HPA), following Juan
    Cruz's correlations in http://journals.sfu.ca/ts/index.php/ts/article/viewFile/760/718

    Note: apply this once to BOTH the rudder and elevator!!!

    Parameters
    ----------
    span
        Stabilizer span [m].
    chord
        Stabilizer mean chord [m].
    dynamic_pressure_at_manuever_speed
        Dynamic pressure at maneuvering speed [Pa].
    n_ribs
        Number of ribs in the wing.
    t_over_c
        Wing airfoil thickness-to-chord ratio.
    include_spar : bool
        Should we include the mass of the spar? Useful if you want to do your own primary
        structure calculations.

    Returns
    -------
    float
        Stabilizer structure mass [kg].
    """
    ### Primary structure
    area = span * chord
    q = dynamic_pressure_at_manuever_speed
    if include_spar:
        W_tss = (span * 4.15e-2 + span**2 * 3.91e-3) * (1 + ((q * area) / 78.5 - 1) / 2)

        mass_primary = W_tss
    else:
        mass_primary = 0

    ### Secondary structure
    ratio_of_rib_spacing_to_chord = (span / n_ribs) / chord

    # Rib mass
    W_tsr = n_ribs * (chord**2 * t_over_c * 1.16e-1 + chord * 4.01e-3)

    # Leading edge sheeting
    W_tsLE = 0.174 * (area**2 * ratio_of_rib_spacing_to_chord ** (4 / 3) / span)

    # Covering
    W_tsc = area * 1.93e-2

    mass_secondary = W_tsr + W_tsLE + W_tsc

    ### Totaling
    correction_factor = (
        (537.8 / (537.8 - 23.7 - 15.1)) * (623.3 / (623.3 - 63.2 - 8.1))
    ) ** 0.5
    # geometric mean of Daedalus elevator and rudder corrections from misc. weight

    return (mass_primary + mass_secondary) * correction_factor


def mass_hpa_tail_boom(
    length_tail_boom,
    dynamic_pressure_at_manuever_speed,
    mean_tail_surface_area,
):
    """
    Find the mass of a tail boom structure of a human powered aircraft (HPA), following Juan
    Cruz's correlations in http://journals.sfu.ca/ts/index.php/ts/article/viewFile/760/718

    Assumes a tubular tail boom of high-modulus (E > 228 GPa) graphite/epoxy.

    Parameters
    ----------
    length_tail_boom
        Length of the tail boom [m]. Calculated as distance from the wing 1/4 chord to the
        furthest tail surface.
    dynamic_pressure_at_manuever_speed
        Dynamic pressure at maneuvering speed [Pa].
    mean_tail_surface_area
        Mean of the areas of the tail surfaces (elevator, rudder).

    Returns
    -------
    float
        Mass of the tail boom [kg].
    """
    length = length_tail_boom
    q = dynamic_pressure_at_manuever_speed
    area = mean_tail_surface_area
    w_tb = (length * 1.14e-1 + length**2 * 1.96e-2) * (1 + ((q * area) / 78.5 - 1) / 2)

    return w_tb


def mass_surface_balsa_monokote_cf(chord, span, mean_t_over_c=0.08):
    """
    Estimate the mass of a lifting surface constructed with balsa-monokote-carbon-fiber
    construction techniques.

    Warning: Not well validated; spar sizing is a guessed scaling and not based on structural
    analysis.

    Parameters
    ----------
    chord
        Wing mean chord [m].
    span
        Wing span [m].
    mean_t_over_c
        Wing thickness-to-chord ratio [unitless].

    Returns
    -------
    float
        Estimated surface mass [kg].
    """
    mean_t = chord * mean_t_over_c
    ### Balsa wood + Monokote + a 1" dia CF tube spar.
    monokote_mass = 0.061 * chord * span * 2  # 0.2 oz/sqft

    rib_density = 200  # mass density, in kg/m^3
    rib_spacing = 0.1  # one rib every x meters
    rib_width = 0.003  # width of an individual rib
    ribs_mass = (
        (mean_t * chord * rib_width)  # volume of a rib
        * rib_density  # density of a rib
        * (span / rib_spacing)  # number of ribs
    )

    spar_mass_1_inch = 0.2113 * span * 1.5  # assuming 1.5x 1" CF tube spar
    spar_mass = (
        spar_mass_1_inch * (mean_t / 0.0254) ** 2
    )  # Rough GUESS for scaling, FIX THIS before using seriously!

    return (monokote_mass + ribs_mass + spar_mass) * 1.2  # for glue


def mass_surface_solid(
    chord,
    span,
    density=2700,  # kg/m^3, defaults to that of aluminum
    mean_t_over_c=0.08,
):
    """
    Estimate the mass of a lifting surface constructed out of a solid piece of material.

    Warning: Not well validated; spar sizing is a guessed scaling and not based on structural
    analysis.

    Parameters
    ----------
    chord
        Wing mean chord [m].
    span
        Wing span [m].
    density
        Density of the material [kg/m^3]. Defaults to that of aluminum.
    mean_t_over_c
        Wing thickness-to-chord ratio [unitless].

    Returns
    -------
    float
        Estimated surface mass [kg].
    """
    mean_t = chord * mean_t_over_c
    volume = chord * span * mean_t
    return density * volume


if __name__ == "__main__":
    import aerosandbox as asb
    import aerosandbox.numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set(palette=sns.color_palette("husl"))

    # Daedalus wing mass validation
    print(
        "Daedalus wing, estimated mass: %f"
        % mass_hpa_wing(
            span=34,
            chord=0.902,
            vehicle_mass=104.1,
            n_ribs=100,
            n_wing_sections=5,
            type="one-wire",
        )
    )
    print("Daedalus wing, actual mass: %f" % 18.9854)

    nr = np.linspace(1, 400, 401)
    m = mass_hpa_wing(
        span=34,
        chord=0.902,
        vehicle_mass=104.1,
        n_ribs=nr,
        n_wing_sections=5,
        type="one-wire",
    )
    plt.plot(nr, m)
    plt.ylim((15, 20))
    plt.grid(True)
    plt.xlabel("Number of ribs")
    plt.ylabel("Wing mass [kg]")
    plt.title("Daedalus Wing Rib Count Optimization Test")
    plt.show()

    # Test rib number optimization
    opti = asb.Opti()
    nr_opt = opti.variable(init_guess=100)
    opti.minimize(
        mass_hpa_wing(
            span=34,
            chord=0.902,
            vehicle_mass=104.1,
            n_ribs=nr_opt,
            n_wing_sections=5,
            type="one-wire",
        )
    )
    sol = opti.solve()
    print(f"Optimal number of ribs: {sol(nr_opt)}")

    print(
        "Daedalus elevator, estimated mass: %f"
        % mass_hpa_stabilizer(
            span=4.26,
            chord=0.6,
            dynamic_pressure_at_manuever_speed=1 / 2 * 1.225 * 7**2,
            n_ribs=20,
        )
    )

    # Test Cruz and physics-based mass models
    span = 34
    mass_total = 104.1

    mass_wing_primary_cruz = mass_hpa_wing(
        span=span,
        chord=0.902,
        vehicle_mass=mass_total,
        n_ribs=sol(nr_opt),
        n_wing_sections=1,
        type="cantilevered",
    ) - mass_hpa_wing(
        span=span,
        chord=0.902,
        vehicle_mass=mass_total,
        n_ribs=sol(nr_opt),
        n_wing_sections=1,
        type="cantilevered",
        include_spar=False,
    )

    mass_wing_primary_physics = mass_wing_spar(span=span, mass_supported=mass_total)
