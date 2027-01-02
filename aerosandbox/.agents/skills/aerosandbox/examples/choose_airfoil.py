"""Which airfoil should my airplane use?

Ranks the airfoils of AeroSandbox's database (about 2,200) by their drag in cruise and
climb, at the lift coefficients and Reynolds numbers of your airplane. Leaves out those
that stall too early, twist the wing too much, or are too thin to build. Often, several
airfoils end up within a few percent of the least drag, which is less than the method
can tell apart. Of these, takes the one with the highest maximum lift. The polars come
from NeuralFoil, a neural network trained on XFoil. The check uses a panel method, the
drag of a flat plate, and XFoil itself if you have it. Not covered: induced drag, flaps,
and dirt or rain on the wing. Above about Mach 0.6, the drag is a rough estimate.
"""

import shutil

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library.aerodynamics.viscous import Cf_flat_plate

##### Inputs: change these for your airplane
mass = 5.0  # kg
wing_area = 0.50  # m^2
chord = 0.25  # m, mean chord of the wing
altitude = 0.0  # m
cruise_speed = 18.0  # m/s
climb_speed = 13.0  # m/s, or the speed of slow flight
stall_speed = 12.0  # m/s, highest that you accept, without flaps
climb_share = 0.2  # part of the flight time spent in climb or slow flight

min_thickness = 0.09  # of the chord; a thicker wing has room for a lighter spar
max_thickness = 0.14
min_CM = -0.10  # moment coefficient; 0 or more for a flying wing without sweep
min_rear_thickness = 1.0  # mm, at 95% of the chord: what you can build
n_crit = 9  # 9: smooth wing in calm air; 5: turbulent air or a rougher wing

wing_to_airfoil_CL_max = 0.9  # a wing stalls before its airfoil does (assumption)
equal_drag = 0.03  # 3%: about the error of the method (assumption)

##### What the airfoil must do: lift coefficient and Reynolds number at each speed
atmo = asb.Atmosphere(altitude=altitude)
speeds = np.array([cruise_speed, climb_speed, stall_speed])
CL = mass * 9.81 / (0.5 * atmo.density() * speeds**2 * wing_area)
CL[2] /= wing_to_airfoil_CL_max
Re = atmo.density() * speeds * chord / atmo.dynamic_viscosity()
mach = speeds / atmo.speed_of_sound()
print("             CL     Reynolds number")
for name, CL_i, Re_i in zip(["Cruise", "Climb", "Stall"], CL, Re):
    print(f"{name:<10}{CL_i:5.2f}{Re_i:13,.0f}")

##### Search the database. The third point is there so that no airfoil stalls too early.
try:
    airfoils = asb.find_airfoils(
        CL=CL,
        Re=Re,
        mach=mach,
        min_thickness=min_thickness,
        max_thickness=max_thickness,
        min_CM=min_CM,
        n_crit=n_crit,
    )
except ValueError as error:
    raise ValueError(
        f"{error} Relax that limit. If the CL is out of reach, raise `stall_speed` or "
        "`wing_area`: without flaps, airfoils reach a CL of about 1.2 to 2."
    ) from error
airfoils["rear_thickness"] = [
    1000 * chord * asb.Airfoil(name).local_thickness(0.95) for name in airfoils["name"]
]
airfoils = airfoils[airfoils["rear_thickness"] >= min_rear_thickness]
if len(airfoils) == 0:
    raise ValueError(
        f"No airfoil is {min_rear_thickness} mm thick at 95% of the chord."
    )

# Rank by the energy that the drag takes: drag times speed, times the share of the time.
weights = np.array([1 - climb_share, climb_share]) * speeds[:2] ** 3
weights /= np.sum(weights)
airfoils["drag"] = weights[0] * airfoils["CD_0"] + weights[1] * airfoils["CD_1"]
airfoils = airfoils.sort_values("drag", ignore_index=True)
extra_drag = airfoils["drag"] / airfoils["drag"].min() - 1
n_equal = np.sum(extra_drag <= equal_drag)
best_few = airfoils.head(max(n_equal, 5)).copy()

##### Compare the best few over the whole polar, at the stall speed
print(f"\n{len(airfoils)} airfoils meet the limits. Those with the least drag:")
print("              Extra      CD      CD     Max.  Lift lost  95% chord  Confi-")
print("Airfoil        drag  cruise   climb       CL  in a stall  thickness  dence")
alpha = np.arange(-5, 25, 0.25)
polars = {}
for i, row in best_few.iterrows():
    polar = asb.Airfoil(row["name"]).get_aero_from_neuralfoil(
        alpha_deg=alpha, Re=Re[2], mach=mach[2], n_crit=n_crit
    )
    stall = np.argmax(polar["CL"])
    best_few.loc[i, "CL_max"] = CL_max = polar["CL"][stall]
    # How gentle is the stall? The lift that is lost 3 degrees beyond it.
    lift_lost = 1 - np.interp(alpha[stall] + 3, alpha, polar["CL"]) / CL_max
    print(
        f"{row['name']:<12}{extra_drag[i]:7.1%}{row.CD_0:8.4f}{row.CD_1:8.4f}"
        f"{CL_max:9.2f}{lift_lost:12.0%}{row.rear_thickness:8.1f} mm"
        f"{row.analysis_confidence:7.2f}"
    )
    polars[row["name"]] = polar  # To plot them, for example

# Among airfoils with equal drag, take the one that lifts most.
best = best_few.loc[best_few["CL_max"][:n_equal].idxmax()]
print(f"\nChoice: {best['name']}, {best.thickness:.1%} thick, lowest CM {best.CM:.3f}")

##### Check the choice in cruise and climb without the neural network
# Some files of the database have few points, so take the smooth shape that the network
# analyzed. Build this one, too.
airfoil = asb.Airfoil(best["name"]).to_kulfan_airfoil().to_airfoil()
CD = np.array([best["CD_0"], best["CD_1"]])

# A panel method gives the lift without friction: normally a little more, but often less
# if the trailing edge bends up. 0.5 is the lift of about 5 degrees of angle of attack.
CL_frictionless = []
for i in range(2):
    opti = asb.Opti()
    panel_method = asb.AirfoilInviscid(
        airfoil.repanel(n_points_per_side=60),
        asb.OperatingPoint(velocity=1, alpha_deg=best[f"alpha_deg_{i}"]),
        opti=opti,
    )
    sol = opti.solve(verbose=False)
    CL_frictionless.append(sol(panel_method.CL) / np.sqrt(1 - mach[i] ** 2))
lift_lost_to_friction = np.array(CL_frictionless) - CL[:2]
# The least drag that is possible: smooth flow over both sides of a flat plate.
CD_plate = 2 * Cf_flat_plate(Re[:2], method="blasius")

print("\nCheck                              Cruise    Climb")
print(f"  CL, wanted                    {CL[0]:9.3f}{CL[1]:9.3f}")
print("  CL without friction           {:9.3f}{:9.3f}".format(*CL_frictionless))
print(f"  CD, neural network            {CD[0]:9.4f}{CD[1]:9.4f}")
print("  CD, laminar flat plate        {:9.4f}{:9.4f}".format(*CD_plate))
if np.any(np.abs(lift_lost_to_friction) > 0.5) or np.any(CD < CD_plate):
    print("  WARNING: this is not plausible. Check this airfoil before you use it.")

CD_xfoil = np.array([np.nan, np.nan])  # Stays so if XFoil finds no solution, or fails
if shutil.which("xfoil"):
    for i in range(2):
        xfoil = asb.XFoil(airfoil, Re=Re[i], mach=mach[i], n_crit=n_crit)
        try:
            # Step up to the CL, or XFoil may find the solution beyond the stall.
            polar = xfoil.cl(CL[i] * np.array([0.6, 0.8, 1.0]))
            for CL_xfoil, CD_i in zip(polar["CL"], polar["CD"]):
                if np.abs(CL_xfoil - CL[i]) < 0.01:  # The last step, if it converged
                    CD_xfoil[i] = CD_i
        except asb.XFoil.XFoilError as error:
            print(f"  XFoil failed: {error}")
    print("  CD, XFoil                     {:9.4f}{:9.4f}".format(*CD_xfoil))
    print("  Difference                    {:9.1%}{:9.1%}".format(*(CD_xfoil / CD - 1)))
else:
    print("  To check the drag too, install XFoil (free) and run this script again.")
