# From Raymer, Aircraft Design: A Conceptual Approach, 5th Ed.
# Table 15.4
advanced_composites = {
    # Format:
    # "component"         : (low, high)
    "wing": (0.85, 0.90),
    "tails": (0.83, 0.88),
    "fuselage/nacelle": (0.90, 0.95),
    "landing_gear": (0.95, 1),
    "air_induction_system": (0.85, 0.90),
}

advanced_composites = {  # Here, we convert this to a dictionary of average values.
    k: (v[0] + v[1]) / 2 for k, v in advanced_composites.items()
}
"""Factors on the mass of components that are made of advanced composites, by component: the middle of Raymer's ranges."""

braced_wing = 0.82
"""Factor on the mass of a wing with struts or wires."""

braced_biplane = 0.6
"""Factor on the mass of the wings of a braced biplane."""

wood_fuselage = 1.60
"""Factor on the mass of a fuselage made of wood."""

steel_tube_fuselage = 1.80
"""Factor on the mass of a fuselage made of steel tubes."""

flying_boat_hull = 1.25
"""Factor on the mass of the hull of a flying boat."""

carrier_based_fuselage = 1.25
"""Factor on the mass of the fuselage of an airplane that lands on aircraft carriers."""

carrier_based_landing_gear = 1.25
"""Factor on the mass of the landing gear of an airplane that lands on aircraft carriers."""
