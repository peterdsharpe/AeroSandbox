"""How do I size a small electric fixed-wing UAV?

Finds the wing span, chord, cruise speed and battery mass that carry a 2 kg payload for
one hour at sea level with the lowest total mass. All of them are optimized together
with `asb.Opti`, because each one changes the best value of the others. Wing section
drag comes from NeuralFoil at the actual Reynolds number; the wing mass comes from a
spar sized for bending, so long, thin wings are heavy. Tail size and efficiencies are
assumptions. Not covered: stability, wing stiffness and flutter, takeoff and landing.
"""

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library import propulsion_electric
from aerosandbox.library.aerodynamics.viscous import Cf_flat_plate

##### Inputs: change these for your aircraft
payload_mass = 2.0  # kg
endurance = 3600  # s, in level cruise
stall_speed_limit = 10.0  # m/s, slow enough to launch by hand or bungee
cruise_to_stall_speed = 1.2  # at least; a margin for gusts
climb_rate = 3.0  # m/s, sets the size of the motor
g = 9.81  # m/s^2

airfoil = asb.Airfoil("sd7037")
tail_airfoil = asb.Airfoil("naca0010")
CL_max = 1.2  # of the whole wing, without flaps (assumption)
span_efficiency = 0.85  # rectangular wing with a fuselage; 1 is the ideal (assumption)
fuselage_length, fuselage_diameter = 1.0, 0.14  # m
tail_area_ratio = 0.20  # area of all tail surfaces, divided by wing area (assumption)

friction_drag_margin = 1.3  # gaps, joints, antennas, sensors, rough skin (assumption)

propulsion_efficiency = (
    0.60  # battery to thrust: propeller, motor, controller (assumption)
)
avionics_power = 10.0  # W, autopilot, radio and payload
usable_battery_fraction = 0.80  # the rest is the reserve, and protects the battery

avionics_mass = 0.30  # kg, with servos and wiring
fuselage_mass = 0.45  # kg
propeller_mass = 0.05  # kg
skin_mass_per_area = 1.0  # kg/m^2 of planform: foam core, skins, glue (assumption)
ultimate_load_factor = 6.0  # 4 g limit load times a safety factor of 1.5
spar_stress = 400e6  # Pa, allowable stress of carbon in compression (assumption)
spar_density = 1600.0  # kg/m^3, carbon composite

##### Design variables. The bounds only keep the solver in a sensible region.
opti = asb.Opti()
span = opti.variable(init_guess=2.5, lower_bound=0.5, upper_bound=8)  # m
chord = opti.variable(init_guess=0.25, lower_bound=0.05, upper_bound=1)  # m
speed = opti.variable(init_guess=15, lower_bound=5, upper_bound=40)  # m/s, cruise
battery_mass = opti.variable(init_guess=1, lower_bound=0.05, upper_bound=10)  # kg
total_mass = opti.variable(init_guess=5, lower_bound=2, upper_bound=30)  # kg
alpha = opti.variable(init_guess=4, lower_bound=-5, upper_bound=12)  # deg, wing section

##### Aerodynamics
atmo = asb.Atmosphere(altitude=0)
rho, mu = atmo.density(), atmo.dynamic_viscosity()
q = 0.5 * rho * speed**2  # Pa, dynamic pressure
wing_area = span * chord
weight = total_mass * g

section = airfoil.get_aero_from_neuralfoil(alpha=alpha, Re=rho * speed * chord / mu)
CL = section["CL"]
CD_induced = CL**2 / (np.pi * span_efficiency * span / chord)

# Fuselage: skin friction of a flat plate with the same surface area as a cylinder.
fuselage_CD = Cf_flat_plate(rho * speed * fuselage_length / mu)
fuselage_area = np.pi * fuselage_diameter * fuselage_length

# Tail: a symmetric airfoil at zero lift, with a chord of 0.6 wing chords.
tail_Re = rho * speed * 0.6 * chord / mu
tail_CD = tail_airfoil.get_aero_from_neuralfoil(alpha=0, Re=tail_Re)["CD"]

drag = {
    "Wing, induced": q * wing_area * CD_induced,
    "Wing, friction": q * wing_area * section["CD"] * friction_drag_margin,
    "Fuselage": q * fuselage_area * fuselage_CD * friction_drag_margin,
    "Tail": q * tail_area_ratio * wing_area * tail_CD * friction_drag_margin,
}
total_drag = sum(drag.values())
stall_speed = np.sqrt(2 * weight / (rho * wing_area * CL_max))

##### Power and energy
cruise_power = total_drag * speed / propulsion_efficiency + avionics_power
climb_power = cruise_power + weight * climb_rate / propulsion_efficiency
battery_energy = cruise_power * endurance / 3600 / usable_battery_fraction  # Wh

##### Wing spar: a cap at the top and one at the bottom of the wing carry the root
# bending moment as a pair of forces. Lift spread evenly over the span: slightly
# pessimistic.
root_moment = ultimate_load_factor * weight * span / 8  # N*m
spar_height = 0.85 * airfoil.max_thickness() * chord  # m, between the caps
cap_force = root_moment / spar_height  # N
cap_area = cap_force / spar_stress  # m^2, kept constant along the span

mass = {
    "Payload": payload_mass,
    "Battery": battery_mass,
    "Wing skin and core": skin_mass_per_area * wing_area,
    "Wing spar": 2 * cap_area * span * spar_density * 1.5,  # 1.5: shear web and glue
    "Tail": skin_mass_per_area * tail_area_ratio * wing_area,
    "Fuselage": fuselage_mass,
    "Motor": propulsion_electric.mass_motor_electric(max_power=climb_power),
    "Speed controller": propulsion_electric.mass_ESC(max_power=climb_power),
    "Propeller": propeller_mass,
    "Avionics": avionics_mass,
}

##### Optimize. At the optimum the wing area and the cruise speed sit at the two speed
# limits below, so change those limits first if you want a different airplane.
opti.subject_to(
    [
        q * wing_area * CL == weight,
        total_mass == sum(mass.values()),
        battery_mass >= propulsion_electric.mass_battery_pack(battery_energy),
        stall_speed <= stall_speed_limit,
        speed >= cruise_to_stall_speed * stall_speed,
    ]
)
opti.minimize(total_mass)
sol = opti.solve(verbose=False)

print(f"Wing span:     {sol(span):6.2f} m")
print(f"Wing chord:    {sol(chord):6.3f} m  (aspect ratio {sol(span / chord):.1f})")
print(f"Cruise speed:  {sol(speed):6.2f} m/s  (stalls at {sol(stall_speed):.2f} m/s)")
print(f"Battery mass:  {sol(battery_mass):6.3f} kg  ({sol(battery_energy):.0f} Wh)")
print(f"Total mass:    {sol(total_mass):6.3f} kg")
print("\nMass breakdown [kg]")
for name, value in mass.items():
    print(f"  {name:<20}{np.sum(sol(value)):7.3f}")
print("\nBattery power in cruise [W]")
for name, value in drag.items():
    print(f"  {name:<20}{np.sum(sol(value * speed)) / propulsion_efficiency:7.1f}")
print(f"  {'Avionics':<20}{avionics_power:7.1f}")
print(f"  {'Total':<20}{np.sum(sol(cruise_power)):7.1f}")

##### Check: give the finished airplane a real geometry, and analyze it in AeroBuildup.
# Most of the difference is induced drag: AeroBuildup assumes a lower span efficiency.


def rectangular_wing(x, wing_span, wing_chord, twist, section_airfoil):
    return asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec([x, y, 0], wing_chord, twist, airfoil=section_airfoil)
            for y in (0, wing_span / 2)
        ],
    )


b, c = sol(span), sol(chord)
nose_to_tail = [(-0.3, 0), (-0.25, 0.25), (-0.1, 0.5), (0.4, 0.5), (0.7, 0.1)]
airplane = asb.Airplane(
    wings=[
        # The twist lets the wing lift while the fuselage and the tail are level.
        rectangular_wing(0, b, c, 5, airfoil),
        rectangular_wing(0.7, tail_area_ratio * b / 0.6, 0.6 * c, 0, tail_airfoil),
    ],
    fuselages=[
        asb.Fuselage(
            xsecs=[
                asb.FuselageXSec(
                    [x * fuselage_length, 0, 0], radius=r * fuselage_diameter
                )
                for x, r in nose_to_tail
            ]
        )
    ],
)
op_point = asb.OperatingPoint(velocity=sol(speed), alpha=np.linspace(-3, 5, 30))
aero = asb.AeroBuildup(airplane, op_point).run()
drag_curve = aero["D_induced"] + friction_drag_margin * aero["D_profile"]
check_drag = np.interp(sol(weight), aero["L"], drag_curve)  # where lift = weight
design_drag = np.sum(sol(total_drag))
print(f"\nCheck: drag in cruise is {design_drag:.2f} N here and {check_drag:.2f} N")
print(f"from AeroBuildup on the full geometry ({check_drag / design_drag - 1:+.1%}).")
