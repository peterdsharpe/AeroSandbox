"""What is the fastest way to climb to a given altitude?

Finds the angle of attack over time that takes a light business jet from sea level to 10
km in the least time. The whole flight is one optimization problem (direct collocation):
the state at every time step is a variable, and `asb.DynamicsPointMass2DSpeedGamma` ties
the steps together with the equations of motion. Assumptions: full thrust that falls with
altitude but not with speed (real turbofans lose thrust as they speed up, and then climb
more slowly), a parabolic drag polar without the extra drag near the speed of sound (so
do not trust results above about Mach 0.65), constant mass and no wind. Not covered:
takeoff, fuel burn, and the rotation of the airplane.
"""

from scipy.integrate import solve_ivp

import aerosandbox as asb
import aerosandbox.numpy as np

##### Inputs: round numbers for a light business jet. Replace them with your own.
mass = 6000.0  # kg
g = 9.81  # m/s^2
wing_area = 27.0  # m^2
aspect_ratio = 9.5
oswald_efficiency = 0.80
CD0 = 0.022  # drag coefficient at zero lift
CL_per_degree = 0.09  # lift slope of the whole airplane, 1/deg
alpha_zero_lift = -2.0  # deg
thrust_sea_level = 20e3  # N, both engines, in flight (less than the static rating)
thrust_exponent = 0.7  # thrust falls as (air density / sea-level density) ** 0.7

altitude_final = 10e3  # m
speed_initial = 80.0  # m/s, just after takeoff
mach_final = 0.6  # at least; otherwise the jet trades its speed for height at the end
mach_limit = 0.72
load_factor_min, load_factor_max = 0.0, 2.5  # lift divided by weight
alpha_min, alpha_max = -2.0, 10.0  # deg, below stall

density_sea_level = asb.Atmosphere(altitude=0).density()


def aerodynamics_and_thrust(altitude, speed, alpha):
    """Return lift, drag and thrust [N], for numbers or optimization variables."""
    density = asb.Atmosphere(altitude=altitude).density()
    CL = CL_per_degree * (alpha - alpha_zero_lift)
    CD = CD0 + CL**2 / (np.pi * oswald_efficiency * aspect_ratio)
    qS = 0.5 * density * speed**2 * wing_area
    thrust = thrust_sea_level * (density / density_sea_level) ** thrust_exponent
    return qS * CL, qS * CD, thrust


def fastest_climb(N):
    """Solve the climb with N points in time; return time, trajectory and Mach."""
    opti = asb.Opti()
    time_final = opti.variable(init_guess=600, lower_bound=10, upper_bound=7200)  # s
    time = np.linspace(0, time_final, N)

    dyn = asb.DynamicsPointMass2DSpeedGamma(
        mass_props=asb.MassProperties(mass=mass),
        x_e=opti.variable(init_guess=np.linspace(0, 80e3, N)),  # m, distance flown
        z_e=opti.variable(init_guess=np.linspace(0, -altitude_final, N)),  # m, down
        speed=opti.variable(init_guess=150, n_vars=N, lower_bound=10, upper_bound=300),
        # Gamma, the climb angle, is in radians; alpha, the angle of attack, in degrees.
        gamma=opti.variable(init_guess=0.1, n_vars=N, lower_bound=-1, upper_bound=1),
        alpha=opti.variable(
            init_guess=2,
            n_vars=N,
            lower_bound=alpha_min,
            upper_bound=alpha_max,
        ),
    )
    lift, drag, thrust = aerodynamics_and_thrust(dyn.altitude, dyn.speed, dyn.alpha)
    max_lift, _, _ = aerodynamics_and_thrust(dyn.altitude, dyn.speed, alpha_max)
    dyn.add_force(Fx=-drag, Fz=-lift, axes="wind")  # wind axes: x forward, z down
    dyn.add_force(Fx=thrust, axes="body")
    dyn.add_gravity_force(g=g)
    dyn.constrain_derivatives(opti, time)

    mach = dyn.speed / asb.Atmosphere(altitude=dyn.altitude).speed_of_sound()
    load_factor = lift / (mass * g)
    opti.subject_to(
        [
            dyn.x_e[0] == 0,
            dyn.altitude[0] == 0,
            dyn.speed[0] == speed_initial,
            dyn.gamma[0] == 0,
            dyn.altitude[-1] / altitude_final == 1,
            dyn.gamma[-1] == 0,  # arrive in level flight ...
            max_lift[-1] / (mass * g) >= 1,  # ... and fast enough to stay in it
            mach[-1] >= mach_final,
            dyn.altitude / altitude_final >= 0,
            mach <= mach_limit,
            load_factor >= load_factor_min,
            load_factor <= load_factor_max,
        ]
    )
    opti.minimize(time_final)
    # "Infeasible_Problem_Detected" here means that no such climb exists within the bounds
    # above, most often because the thrust is too low for this altitude and Mach number.
    # Raise the thrust, or lower altitude_final or mach_final.
    sol = opti.solve(verbose=False)
    return sol(time), sol(dyn), sol(mach)


##### Check: fly the optimal angle of attack with an independent, adaptive integrator
# (SciPy). The equations of motion are written out here, so this also checks the setup
# of the problem.
def fly(time, alpha_schedule, initial_state):
    def state_derivatives(t, state):
        _, altitude, speed, gamma = state
        alpha = np.interp(t, time, alpha_schedule)
        lift, drag, thrust = aerodynamics_and_thrust(altitude, speed, alpha)
        a = np.radians(alpha)
        return [
            speed * np.cos(gamma),
            speed * np.sin(gamma),
            (thrust * np.cos(a) - drag) / mass - g * np.sin(gamma),
            (thrust * np.sin(a) + lift) / (mass * speed) - g * np.cos(gamma) / speed,
        ]

    return solve_ivp(
        state_derivatives,
        (0, time[-1]),
        initial_state,
        rtol=1e-8,
        atol=1e-8,
        max_step=5,
    )


# A finer mesh costs more but follows the true motion more closely. When the climb time
# stops changing and the simulated altitude meets the target, the mesh is fine enough.
print("        Climb time  Simulated final  Simulated final")
print("Points         [s]     altitude [m]      speed [m/s]")
for N in (60, 120):
    time, dyn, mach = fastest_climb(N)
    flight = fly(time, dyn.alpha, [0, 0, speed_initial, 0])
    print(f"{N:6d}{time[-1]:12.2f}{flight.y[1, -1]:17.1f}{flight.y[2, -1]:17.2f}")

climb_time = time[-1]
simulated_altitude, simulated_speed = flight.y[1, -1], flight.y[2, -1]
print(f"\nFastest climb to {altitude_final / 1e3:.0f} km: {climb_time:.0f} s")
print(
    f"Ground distance {dyn.x_e[-1] / 1e3:.0f} km, final speed {dyn.speed[-1]:.1f} m/s"
)
print("\n Time  Altitude  Speed  Mach  Climb angle  Angle of attack")
print("  [s]       [m]  [m/s]              [deg]            [deg]")
for t in np.arange(60, climb_time, 60):
    h, V, M, gamma, alpha = (
        np.interp(t, time, x)
        for x in (dyn.altitude, dyn.speed, mach, dyn.gamma, dyn.alpha)
    )
    print(f"{t:5.0f}{h:10.0f}{V:7.1f}{M:6.2f}{np.degrees(gamma):13.1f}{alpha:17.2f}")
print(
    f"\nCheck: the simulated flight ends at {simulated_altitude:.1f} m "
    f"({simulated_altitude - altitude_final:+.1f} m from the target)\nand at "
    f"{simulated_speed:.2f} m/s ({simulated_speed - dyn.speed[-1]:+.2f} m/s)."
)
