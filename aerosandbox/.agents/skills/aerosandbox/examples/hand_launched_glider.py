"""Which wing area and aspect ratio give a hand-launched glider the lowest sink rate?

Optimizes the wing span, chord and gliding speed together with `asb.Opti`. For a given
span, a narrower wing weighs less and has less surface to rub against the air, but it
flies at a lower Reynolds number (speed times chord, divided by the viscosity of air),
where airfoils have more drag. So the section drag comes from NeuralFoil at the actual
Reynolds number. Assumptions: a rectangular wing in steady, straight, still-air flight.
Not covered: turning flight, stability, and the launch height, which may favor a smaller
wing. The optimum is flat: with these inputs, aspect ratios from 7 to 9 differ by about
1% in sink rate.
"""

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library.aerodynamics.viscous import Cf_flat_plate

##### Inputs
equipment_mass = 0.12  # kg: fuselage, tail boom, radio, servos, battery
# The limit of the FAI contest class F3K. Without a limit, the optimum is a wing of
# several meters that nobody can throw.
span_limit = 1.5  # m
airfoil = asb.Airfoil("ag45c-03")
span_efficiency = 0.95  # for the induced drag; 1 is the ideal (assumption)
fuselage_drag_area = 0.0004  # m^2, drag divided by dynamic pressure (assumption)
tail_area_ratio = 0.15  # area of all tail surfaces, divided by wing area
tail_chord_ratio = 0.5  # tail chord, divided by wing chord
g = 9.81  # m/s^2

# Wing construction: a foam core, glass skins and a carbon spar (all assumptions)
core_density = 30.0  # kg/m^3
skin_mass_per_area = 0.10  # kg/m^2, for each side
spar_density = 1600.0  # kg/m^3
spar_stress = 600e6  # Pa, allowable
launch_load_factor = 30.0  # lift divided by weight, in the pull-up after the throw

atmo = asb.Atmosphere(altitude=0)
rho, mu = atmo.density(), atmo.dynamic_viscosity()


def total_mass(span, chord):
    """Return the mass of the whole glider in kg."""
    skins = 2 * skin_mass_per_area * span * chord
    core = core_density * airfoil.area() * chord**2 * span
    tail = tail_area_ratio * skins
    # The spar carries the bending moment of the launch, lift * span / 8, with one cap
    # at the top and one at the bottom of the wing. That makes its mass a fraction of
    # the total mass.
    spar_height = 0.85 * airfoil.max_thickness() * chord
    cap_area_per_kg = launch_load_factor * g * span / 8 / (spar_height * spar_stress)
    caps_fraction = 2 * cap_area_per_kg * span * spar_density
    spar_fraction = 1.5 * caps_fraction  # with the shear web and glue
    return (equipment_mass + skins + core + tail) / (1 - spar_fraction)


def drag_coefficients(span, chord, speed, alpha):
    """Return the lift coefficient and the parts of the drag coefficient."""
    Re = rho * speed * chord / mu
    section = airfoil.get_aero_from_neuralfoil(alpha_deg=alpha, Re=Re)
    CL = section["CL"]
    return CL, {
        "section": section["CD"],
        "induced": CL**2 / (np.pi * span_efficiency * span / chord),
        "tail and fuselage": 2 * Cf_flat_plate(Re * tail_chord_ratio) * tail_area_ratio
        + fuselage_drag_area / (span * chord),
    }


##### Optimize
opti = asb.Opti()
span = opti.variable(init_guess=1.2, lower=0.5)  # m
chord = opti.variable(init_guess=0.15, lower=0.05, upper=0.5)  # m
speed = opti.variable(init_guess=6, lower=2, upper=15)  # m/s
alpha = opti.variable(init_guess=4, lower=-2, upper=10)  # deg, wing section

wing_area = span * chord
weight = total_mass(span, chord) * g
CL, CD_parts = drag_coefficients(span, chord, speed, alpha)
CD = sum(CD_parts.values())
sink_rate = speed * CD / CL  # m/s, for shallow glides

opti.subject_to(0.5 * rho * speed**2 * wing_area * CL == weight, name="lift", source="physics")
opti.subject_to(span <= span_limit, name="span", source="rule", why="the largest span of the class F3K")
# The sink rate, in its parts: each part of the drag sinks the glider by its share
opti.minimize({name: speed * part / CL for name, part in CD_parts.items()})
sol = opti.solve(verbose=False)

best_sink_rate = sol(sink_rate)
print(f"Wing area:       {sol(wing_area):7.3f} m^2")
print(f"Aspect ratio:    {sol(span / chord):7.2f}")
print(f"Span, chord:     {sol(span):7.3f} m, {sol(chord):.3f} m")
print(f"Total mass:      {sol(weight) / g:7.3f} kg")
print(f"Gliding speed:   {sol(speed):7.2f} m/s (CL {sol(CL):.2f})")
print(f"Reynolds number: {sol(rho * speed * chord / mu):7.0f}")
print(f"Lowest sink rate:{best_sink_rate:7.3f} m/s")

# What each limit costs, how far that holds, and what easing it changes in each part of the sink rate
print(sol.sensitivity_report(ranges=True))

##### Check: try a grid of aspect ratios and angles of attack, without an optimizer.
# This tests the optimization, not the models, which both of them share.
best_span = sol(span)
alphas = np.linspace(2, 9, 36)
aspect_ratios = max(2, round(sol(span / chord)) - 4) + np.arange(0, 11.1, 0.5)
grid_sink_rates = []
print(f"\nThe trade at a span of {best_span:.2f} m, each row at its best speed:")
print("Aspect   Mass  Speed  Reynolds  Section  Induced  Sink rate")
print(" ratio   [kg]  [m/s]    number       CD       CD      [m/s]")
for aspect_ratio in aspect_ratios:
    c = best_span / aspect_ratio
    m = total_mass(best_span, c)
    V = 6 * np.ones_like(alphas)
    cl, parts = drag_coefficients(best_span, c, V, alphas)
    for _ in range(5):  # the lift coefficient depends a little on the speed, so repeat
        V = np.sqrt(2 * m * g / (rho * best_span * c * cl))
        cl, parts = drag_coefficients(best_span, c, V, alphas)
    sink = V * sum(parts.values()) / cl
    i = np.argmin(sink)
    grid_sink_rates.append(sink[i])
    if len(grid_sink_rates) % 4 == 1:
        print(
            f"{aspect_ratio:6.0f}{m:7.3f}{V[i]:7.2f}{rho * V[i] * c / mu:10.0f}"
            f"{parts['section'][i]:9.4f}{parts['induced'][i]:9.4f}{sink[i]:11.3f}"
        )
grid_best = np.argmin(np.array(grid_sink_rates))
grid_sink_rate = grid_sink_rates[grid_best]
print(
    f"\nCheck: the best of {len(aspect_ratios)} aspect ratios is "
    f"{aspect_ratios[grid_best]:.1f}. It sinks at {grid_sink_rate:.3f} m/s,\n"
    f"{grid_sink_rate - best_sink_rate:+.4f} m/s from the optimum."
)
