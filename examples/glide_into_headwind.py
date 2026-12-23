"""How far can a sailplane glide from 1000 m into a headwind, and how fast should it fly?

Finds the speed that gives the longest distance over the ground, with and without wind.
The drag comes from `asb.AeroBuildup` on a simple geometry of a 15 m sailplane, inside
an `asb.Opti` optimization. Assumptions: a steady, straight glide; the same wind at
every height; the air of the middle height, 500 m, for the whole glide. Not covered:
rising and sinking air, the height needed for a circuit and landing, and the small drag
of the elevator deflection that trims the airplane.
"""

import aerosandbox as asb
import aerosandbox.numpy as np

##### Inputs
start_height = 1000.0  # m above the landing place
headwind = 10.0  # m/s
mass = 350.0  # kg, with pilot
g = 9.81  # m/s^2

wing_airfoil = asb.Airfoil("fx61163")
tail_airfoil = asb.Airfoil("naca0010")

airplane = (
    asb.Airplane(  # Round numbers for a 15 m sailplane. x aft, y right, z up, in m
        wings=[
            asb.Wing(
                name="Wing",
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0.00, 0.0, 0.00], chord=0.95, airfoil=wing_airfoil
                    ),
                    asb.WingXSec(
                        xyz_le=[0.03, 4.5, 0.24], chord=0.80, airfoil=wing_airfoil
                    ),
                    asb.WingXSec(
                        xyz_le=[0.20, 7.5, 0.40], chord=0.40, airfoil=wing_airfoil
                    ),
                ],
            ),
            asb.Wing(
                name="Horizontal tail",
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[4.1, 0.0, 1.2], chord=0.50, airfoil=tail_airfoil
                    ),
                    asb.WingXSec(
                        xyz_le=[4.2, 1.3, 1.2], chord=0.30, airfoil=tail_airfoil
                    ),
                ],
            ),
            asb.Wing(
                name="Vertical tail",
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[3.7, 0, 0.0], chord=0.90, airfoil=tail_airfoil
                    ),
                    asb.WingXSec(
                        xyz_le=[4.0, 0, 1.2], chord=0.60, airfoil=tail_airfoil
                    ),
                ],
            ),
        ],
        fuselages=[
            asb.Fuselage(
                name="Fuselage",
                xsecs=[
                    asb.FuselageXSec(xyz_c=[x, 0, -0.1], radius=radius)
                    for x, radius in [
                        (-2.0, 0.0),
                        (-1.8, 0.15),
                        (-1.2, 0.30),
                        (-0.4, 0.35),
                        (0.4, 0.30),
                        (1.5, 0.14),
                        (4.6, 0.08),
                    ]
                ],
            )
        ],
    )
)
atmo = asb.Atmosphere(altitude=start_height / 2)
weight = mass * g

##### Optimize
opti = asb.Opti()
wind = opti.parameter()  # m/s, headwind: a fixed number in each solve
speed = opti.variable(init_guess=35, lower_bound=20, upper_bound=80)  # m/s, airspeed
alpha = opti.variable(init_guess=0, lower_bound=-6, upper_bound=8)  # deg
op_point = asb.OperatingPoint(atmosphere=atmo, velocity=speed, alpha=alpha)
aero = asb.AeroBuildup(airplane, op_point).run()

# In a steady glide, the weight has a part along the flight path, which balances the
# drag, and a part across it, which balances the lift.
sin_glide_angle = aero["D"] / weight
cos_glide_angle = np.sqrt(1 - sin_glide_angle**2)
opti.subject_to(aero["L"] / weight == cos_glide_angle)

glide_time = start_height / (speed * sin_glide_angle)  # s
distance = (speed * cos_glide_angle - wind) * glide_time  # m, over the ground
opti.maximize(distance / start_height)

sol = opti.solve(parameter_mapping={wind: 0}, verbose=False)
speed_still, distance_still = sol(speed), np.sum(sol(distance))
sol = opti.solve(parameter_mapping={wind: headwind}, verbose=False)
speed_wind, distance_wind = sol(speed), np.sum(sol(distance))

##### Check 1: the graph that glider pilots use, computed without an optimizer. Plot the
# sink rate against airspeed, and draw a line from the headwind on the speed axis. The
# line that just touches the curve has the least height lost per distance covered: it
# touches at the best speed.
alphas = np.linspace(-3.5, 4, 76)
airspeed = 30 * np.ones_like(alphas)
for _ in range(5):  # repeat, because the coefficients depend a little on the speed
    op_point = asb.OperatingPoint(atmosphere=atmo, velocity=airspeed, alpha=alphas)
    aero = asb.AeroBuildup(airplane, op_point).run()
    force_coefficient = np.sqrt(aero["CL"] ** 2 + aero["CD"] ** 2)
    dynamic_pressure = weight / (airplane.s_ref * force_coefficient)
    airspeed = np.sqrt(2 * dynamic_pressure / atmo.density())
glide_angle = np.arctan2(aero["CD"], aero["CL"])
sink_rate = airspeed * np.sin(glide_angle)
forward_speed = airspeed * np.cos(glide_angle)


def tangent(wind_speed):
    """Return the best airspeed [m/s] and distance [m] from the curve of sink rate."""
    distances = start_height * (forward_speed - wind_speed) / sink_rate
    i = np.argmax(distances)
    return airspeed[i], distances[i]


##### Check 2: a formula. If drag = A * V**2 + B / V**2 (constant friction drag
# coefficient, and induced drag), then with x = speed / still-air best speed and u =
# wind / still-air best speed, the tangent condition becomes 2 x^5 - 3 u x^4 - 2 x + u =
# 0.
u = headwind / speed_still
roots = np.roots([2, -3 * u, 0, 0, -2, u])
speed_formula = speed_still * np.max(np.real(roots[np.abs(np.imag(roots)) < 1e-9]))

print(f"From {start_height:.0f} m             Still air   {headwind:.0f} m/s headwind")
print(f"Best airspeed [km/h]    {speed_still * 3.6:9.1f}{speed_wind * 3.6:18.1f}")
print(f"Distance [km]           {distance_still / 1e3:9.2f}{distance_wind / 1e3:18.2f}")

print("\nCheck, best airspeed [km/h] and distance [km] from the other methods:")
graph = [tangent(0), tangent(headwind)]
print(f"  Graph, airspeed       {graph[0][0] * 3.6:9.1f}{graph[1][0] * 3.6:18.1f}")
print(f"  Graph, distance       {graph[0][1] / 1e3:9.2f}{graph[1][1] / 1e3:18.2f}")
print(f"  Formula, airspeed     {'':9}{speed_formula * 3.6:18.1f}")
rule = speed_still + headwind / 2  # a rule of thumb: add half of the headwind
print(f"  Half-the-wind rule    {'':9}{rule * 3.6:18.1f}")
print(
    f"  Airspeed with wind, against the optimization: graph "
    f"{graph[1][0] / speed_wind - 1:+.1%}, formula {speed_formula / speed_wind - 1:+.1%}, "
    f"rule {rule / speed_wind - 1:+.1%}"
)

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot(airspeed * 3.6, sink_rate, color="black", label="Sink rate")
    for w, best_speed in [(0, speed_still), (headwind, speed_wind)]:
        # The tangent goes from the wind speed on the axis through the best point of the
        # curve.
        best_sink = np.interp(best_speed, airspeed[::-1], sink_rate[::-1])
        x = np.array([w, 1.3 * best_speed])
        slope = best_sink / (best_speed - w)
        ax.plot(x * 3.6, slope * (x - w), "--", label=f"Tangent, {w:.0f} m/s headwind")
        ax.plot(best_speed * 3.6, best_sink, "o", color="black")
    ax.set_xlim(0, 200)
    ax.set_ylim(3, 0)  # sink rate downward, as pilots draw it
    ax.set_xlabel("Airspeed [km/h]")
    ax.set_ylabel("Sink rate [m/s]")
    ax.legend()
    plt.show()
