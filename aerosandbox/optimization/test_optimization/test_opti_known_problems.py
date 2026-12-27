"""Whole optimization problems with published or closed-form solutions."""

import math

import casadi as cas
import numpy as onp
import pytest
from scipy import optimize

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.optimization._casadi_engine import _get_jacobian


def test_rosenbrock_in_a_circle():
    """
    Published: (0.7864, 0.6177), at
    https://www.mathworks.com/help/optim/ug/example-nonlinear-constrained-minimization.html
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)
    f = (1 - x) ** 2 + 100 * (y - x**2) ** 2
    opti.minimize(f)
    assert opti.solve(verbose=False)([x, y]) == pytest.approx([1, 1], abs=1e-4)

    opti.subject_to(x**2 + y**2 <= 1)
    assert opti.solve(verbose=False)([x, y]) == pytest.approx(
        [0.7864, 0.6177], abs=1e-4
    )


def test_rosenbrock_in_many_dimensions():
    """The minimum is a vector of ones. The limit keeps out a second, local one."""
    opti = asb.Opti()
    x = opti.variable(init_guess=0.5, n_vars=10, lower_bound=0)
    opti.minimize(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))
    assert opti.solve(verbose=False)(x) == pytest.approx(1, abs=1e-4)


# The Jacobian of the constraints in reverse mode, with several directions at once
REVERSE = {"specific_options": {"nlp_jac_g": {"helper_options": {"ad_weight": 1}}}}


@pytest.mark.parametrize("options", [{}, REVERSE], ids=["own choice", "reverse mode"])
def test_vector_limited_by_one_number(options):
    """
    Each element of a vector has the same limit, a number that depends on many variables. CasADi up to 3.8.2 loses some
    of its derivatives in reverse mode with several directions, unless `Opti` avoids this, and IPOPT then stops at a wrong
    point and reports success.
    """
    ### By symmetry, a = 4 b, where 2 (a - 5)**2 + 4 b**2 is least
    opti = asb.Opti()
    a = opti.variable(init_guess=np.ones(2))
    b = opti.variable(init_guess=np.ones(4))
    opti.subject_to(a <= np.sum(b))
    opti.minimize(np.sum((a - 5) ** 2) + np.sum(b**2))
    assert opti.check()["problems"] == []
    assert opti.solve(verbose=False, options=options)(a) == pytest.approx(np.full(2, 40 / 9), rel=1e-5)

    ### A wing carries its weight in three flight conditions, and thin wings are heavy. By symmetry, all chords are equal
    q = np.array([240, 135, 86.4])  # Dynamic pressures

    def lift_weight_drag(chords, CL):
        area = 0.5 * np.sum(chords)
        weight = 60 + np.sum(5 / chords)
        return q * CL * area, weight, np.sum(q * area * (0.02 + CL**2 / 20))

    opti = asb.Opti()
    chords = opti.variable(init_guess=np.ones(12), lower_bound=0.2)
    CL = opti.variable(init_guess=np.full(3, 0.5))
    lift, weight, drag = lift_weight_drag(chords, CL)
    opti.subject_to(lift >= weight)
    opti.minimize(drag)

    def least_drag(chord):
        chords = np.full(12, chord)
        lift, weight, _ = lift_weight_drag(chords, CL=1)
        return lift_weight_drag(chords, CL=weight / lift)[2]

    assert opti.solve(verbose=False, options=options)(drag) == pytest.approx(
        optimize.minimize_scalar(least_drag, bounds=(0.2, 10), method="bounded").fun,
        rel=1e-6,
    )


def test_vector_limited_by_one_number_in_a_graph_of_casadi():
    """The same limit in a graph of CasADi that a user made, which the translation cannot change: reverse mode, but right."""
    a, b = cas.MX.sym("a", 2), cas.MX.sym("b", 4)
    jacobian = _get_jacobian([a - cas.sum1(b)], cas.vertcat(a, b))
    assert onp.array(cas.Function("j", [a, b], [jacobian])(1, 1)) == pytest.approx(
        onp.array([[1, 0, -1, -1, -1, -1], [0, 1, -1, -1, -1, -1]])
    )


@pytest.mark.parametrize("log_transform", [False, True])
def test_wing_with_the_least_drag(log_transform):
    """
    A rectangular wing with an area of 1 and a given lift coefficient, laminar friction k * chord**-0.5, and induced
    drag CL**2 / pi * chord**2. So, the best chord is (pi * k / (4 * CL**2))**0.4.
    """
    CL = 0.4
    unit_Re = 1.225 * 1 / 1.81e-5  # The Reynolds number of a chord of 1

    opti = asb.Opti()
    chord = opti.variable(init_guess=1, log_transform=log_transform)
    span = opti.variable(init_guess=2, log_transform=log_transform)
    opti.subject_to(chord * span == 1)
    opti.minimize(1.328 * (unit_Re * chord) ** -0.5 + CL**2 / (np.pi * span / chord))
    sol = opti.solve(verbose=False)

    expected = (np.pi * 1.328 * unit_Re**-0.5 / (4 * CL**2)) ** 0.4
    assert sol(chord) == pytest.approx(expected, rel=1e-6)
    assert sol(span) == pytest.approx(1 / expected, rel=1e-6)


@pytest.mark.parametrize("log_transform", [False, True])
def test_wing_aerostructures(log_transform):
    """
    The simple wing of W. Hoburg and P. Abbeel, "Geometric Programming for Aircraft Design Optimization", section 3
    (https://people.eecs.berkeley.edu/~pabbeel/papers/2014-AIAA-GP-aircraft-design.pdf), which has a drag of 303.1 N.
    The initial guess is far off.
    """
    mu = 1.78e-5  # viscosity of air [kg/m/s]
    rho = 1.23  # density of air [kg/m^3]
    W_0 = 4940.0  # aircraft weight excluding wing [N]

    opti = asb.Opti()
    A = opti.variable(init_guess=10, log_transform=log_transform)  # aspect ratio
    S = opti.variable(init_guess=100, log_transform=log_transform)  # wing area [m^2]
    V = opti.variable(init_guess=100, log_transform=log_transform)  # speed [m/s]
    W = opti.variable(init_guess=8e3, log_transform=log_transform)  # weight [N]
    CL = opti.variable(init_guess=1, log_transform=log_transform)

    Re = (rho / mu) * V * (S / A) ** 0.5
    CD_fuselage = 0.031 / S
    CD_wing = 1.2 * 0.074 / Re**0.2 * 2.05  # form factor, friction, wetted area
    CD_induced = CL**2 / (np.pi * A * 0.95)
    q = 0.5 * rho * V**2
    D = q * S * (CD_fuselage + CD_wing + CD_induced)
    W_wing = 45.24 * S + 8.71e-5 * 3.8 * A**1.5 * (W_0 * W * S) ** 0.5 / 0.12

    opti.subject_to(
        [
            W <= q * S * CL,
            W <= 0.5 * rho * S * 1.5 * 22**2,  # takeoff at CL = 1.5 and 22 m/s
            W >= W_0 + W_wing,
        ]
    )
    opti.minimize(D)
    assert opti.solve(verbose=False)(D) == pytest.approx(303.1, abs=0.1)


def test_hanging_chain():
    """A chain of springs above a curved ground, from https://web.casadi.org/blog/opti/"""
    N = 40
    m = 40 / N
    D = 70 * N

    opti = asb.Opti()
    x = opti.variable(init_guess=np.linspace(-2, 2, N))
    y = opti.variable(init_guess=1, n_vars=N)
    lengths = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)
    energy = 0.5 * D * np.sum((lengths - 1 / N) ** 2) + 9.81 * m * np.sum(y)
    opti.minimize(energy)
    opti.subject_to([x[0] == -2, y[0] == 1, x[-1] == 2, y[-1] == 1])
    ground = np.cos(0.1 * x) - 0.5
    opti.subject_to(y >= ground)
    sol = opti.solve(verbose=False)

    assert sol(energy) == pytest.approx(626.462, abs=1e-3)  # As in that blog post
    clearance = sol(y - ground)
    assert np.min(clearance) == pytest.approx(0, abs=1e-6)  # It lies on the ground
    assert clearance == pytest.approx(clearance[::-1], abs=1e-6)


def test_rocket_with_the_least_thrust():
    """
    From rest to rest over a distance of 50 in 100 steps, with a limit on the change of the acceleration for each step.
    From problem set 1 of MIT 6.255, fall 2020; solved with JuMP, in Julia: 0.02181991952
    """
    T = 100
    opti = asb.Opti()
    x = opti.variable(init_guess=np.linspace(0, 50, T))
    v = opti.variable(init_guess=0.5, n_vars=T)
    a = opti.variable(init_guess=0, n_vars=T)
    a_max = opti.variable(init_guess=0)
    opti.subject_to(
        [
            np.diff(x) == v[:-1],
            np.diff(v) == a[:-1],
            x[0] == 0,
            v[0] == 0,
            x[-1] == 50,
            v[-1] == 0,
            opti.bounded(-1e-3, np.diff(a), 1e-3),
            a_max >= a,
            a_max >= -a,
        ]
    )
    opti.minimize(a_max)
    assert opti.solve(verbose=False)(a_max) == pytest.approx(0.02181991952, rel=1e-4)


def test_rocket_with_many_points():
    """
    The least fuel to climb 10 km in 100 s, and to stop there. The best final mass was 301.93 with 100 points and 301.984
    with 10,000. With 3,000, the solver took 86 s instead of 2 s when it kept the scaling of its first matrix.
    """
    n = 3000
    opti = asb.Opti()
    t = np.linspace(0, 100, n)
    altitude = opti.variable(init_guess=np.linspace(0, 1e3, n))
    speed = opti.derivative_of(altitude, t, derivative_init_guess=10)
    mass = opti.variable(init_guess=np.linspace(500, 400, n), lower_bound=1)
    thrust = opti.variable(init_guess=5e3, n_vars=n, lower_bound=0, scale=1e3)
    opti.constrain_derivative(-5e-4 * thrust, mass, t)
    opti.constrain_derivative((thrust - 0.01 * speed**2) / mass - 9.81, speed, t)
    opti.subject_to(
        [
            altitude[0] == 0,
            speed[0] == 0,
            mass[0] == 500,
            altitude[-1] == 1e4,
            speed[-1] == 0,
        ]
    )
    opti.maximize(mass[-1])
    sol = opti.solve(verbose=False, max_runtime=40)
    assert sol(mass[-1]) == pytest.approx(301.98, abs=0.01)


def test_racecar():
    """
    The shortest time for a race car with a speed limit that depends on the position, from
    https://web.casadi.org/blog/ocp/, which has 1.905 (with another integrator).
    """
    N = 50
    opti = asb.Opti()
    t_final = opti.variable(init_guess=1, lower_bound=0)
    t = np.linspace(0, t_final, N)
    x = opti.variable(init_guess=np.linspace(0, 1, N))
    v = opti.derivative_of(x, t, derivative_init_guess=1, method="cubic")
    u = opti.variable(init_guess=np.ones(N), lower_bound=0, upper_bound=1)
    opti.constrain_derivative(u - v, variable=v, with_respect_to=t, method="cubic")
    speed_limit = 1 - np.sin(2 * np.pi * x) / 2
    opti.subject_to([v <= speed_limit, x[0] == 0, v[0] == 0, x[-1] == 1])

    # Without it, the throttle oscillates between neighboring points.
    roughness = np.sum(np.integrate_discrete_squared_curvature(u, t))
    opti.minimize(t_final + 1e-6 * roughness)
    sol = opti.solve(verbose=False)

    assert sol(t_final) == pytest.approx(1.905, rel=3e-3)
    assert sol(u)[:5] == pytest.approx(1, abs=0.01)  # Full throttle at the start
    assert onp.min(sol(speed_limit - v)) == pytest.approx(0, abs=1e-6)


def test_racecar_through_an_adaptive_integrator():
    """
    The same car, but its throttle is a polynomial: a Bezier curve with 10 coefficients. This differentiates twice
    through an ODE that depends on time.

    The best time agrees with multiple shooting with steps of RK4, without `solve_ivp()`, which gives 1.968358.
    """
    n = 10
    opti = asb.Opti()
    t_final = opti.variable(init_guess=2, lower_bound=1e-2)
    coefficients = opti.variable(init_guess=np.ones(n), lower_bound=0, upper_bound=1)

    def derivative(t, state):
        s = t / t_final
        throttle = sum(
            coefficients[i] * math.comb(n - 1, i) * s**i * (1 - s) ** (n - 1 - i)
            for i in range(n)
        )
        return np.array([state[1], throttle - state[1]])

    result = np.solve_ivp(derivative, t_span=(0, t_final), y0=[0, 0])
    x, v = result.y[0, :], result.y[1, :]
    opti.subject_to([v <= 1 - np.sin(2 * np.pi * x) / 2, x[-1] >= 1])
    opti.minimize(t_final)
    assert opti.solve(verbose=False)(t_final) == pytest.approx(1.968358, abs=1e-5)


def test_optimal_control_through_an_adaptive_integrator():
    """
    Move a block by a distance of 1 from rest to rest in a time T, at a cost of T plus the integral of the squared
    acceleration. For a given time, the best acceleration is linear, and its cost is 12 / T**3. So, the best time is
    sqrt(6).
    """
    opti = asb.Opti()
    T = opti.variable(init_guess=1, lower_bound=0.1)
    ends = opti.variable(init_guess=np.array([1, -2]))

    def derivative(t, state):
        acceleration = ends[0] + (ends[1] - ends[0]) * t / T
        return np.array([state[1], acceleration, acceleration**2])

    result = np.solve_ivp(derivative, t_span=(0, T), y0=[0, 0, 0])
    x, v, cost = (result.y[i, -1] for i in range(3))
    opti.subject_to([x == 1, v == 0])
    opti.minimize(T + cost)
    sol = opti.solve(verbose=False)

    assert sol(T) == pytest.approx(6**0.5, rel=1e-4)
    assert sol(cost) == pytest.approx(12 / 6**1.5, rel=1e-4)
    assert sol(ends) == pytest.approx(np.array([6, -6]) / 6, rel=1e-3)
