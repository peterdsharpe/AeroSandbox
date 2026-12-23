import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


def test_constrain_derivatives_bad_state_name_raises_valueerror():
    """
    A typo in `which` used to leak a raw KeyError instead of the intended
    friendly ValueError.
    """
    opti = asb.Opti()
    time = onp.linspace(0, 1, 11)
    dyn = asb.DynamicsPointMass1DVertical(
        mass_props=asb.MassProperties(mass=1),
        z_e=opti.variable(init_guess=onp.zeros(11)),
        w_e=opti.variable(init_guess=onp.zeros(11)),
    )

    with pytest.raises(ValueError, match="does not have a state named"):
        dyn.constrain_derivatives(opti, time, which=["bogus_name"])


def test_constrain_derivatives_valid_names_still_work():
    opti = asb.Opti()
    time = onp.linspace(0, 1, 11)
    dyn = asb.DynamicsPointMass1DVertical(
        mass_props=asb.MassProperties(mass=1),
        z_e=opti.variable(init_guess=onp.zeros(11)),
        w_e=opti.variable(init_guess=onp.zeros(11)),
    )
    dyn.add_gravity_force()
    dyn.constrain_derivatives(opti, time)  # "all"
    opti.subject_to(
        [
            dyn.z_e[0] == 0,
            dyn.w_e[0] == 0,
        ]
    )
    sol = opti.solve(verbose=False)

    # Free-fall from rest: z_e(t) = 0.5 * g * t^2 (z_e points down)
    assert sol(dyn.z_e)[-1] == pytest.approx(0.5 * 9.81 * 1**2, rel=1e-3)


def test_hermite_simpson_block_move_is_exact():
    """
    The minimum-effort block move has a cubic position and a linear force, so Hermite-Simpson collocation solves it
    exactly, on any grid: x = 3 t^2 - 2 t^3, with an effort (integral of force^2) of 12.

    Source: M. Kelly, "An Introduction to Trajectory Optimization", SIAM Review 59(4), 2017, Section 2.
    """
    opti = asb.Opti()
    time = np.linspace(0, 1, 5)
    dyn = asb.DynamicsPointMass1DHorizontal(
        mass_props=asb.MassProperties(mass=1),
        x_e=opti.variable(init_guess=time),
        u_e=opti.variable(init_guess=1, n_vars=5),
    )
    force = opti.variable(init_guess=0, n_vars=5)
    dyn.add_force(Fx=force)
    dyn.constrain_derivatives(opti, time, method="hermite_simpson")
    opti.subject_to(
        [dyn.x_e[0] == 0, dyn.x_e[-1] == 1, dyn.u_e[0] == 0, dyn.u_e[-1] == 0]
    )
    opti.minimize(
        np.sum(
            np.integrate_discrete_intervals(force**2, time, method="hermite_simpson")
        )
    )
    sol = opti.solve(verbose=False)

    assert sol(opti.f) == pytest.approx(12, rel=1e-8)
    assert sol(dyn.x_e) == pytest.approx(3 * time**2 - 2 * time**3, abs=1e-8)
    assert sol(force) == pytest.approx(6 - 12 * time, abs=1e-6)


def test_hermite_simpson_is_fourth_order():
    """
    Solves the (linear) hyper-sensitive problem on two grids, and compares with its closed-form solution, to measure the
    order of accuracy: minimize the integral of (x^2 + u^2) / 2, with dx/dt = -x + u, x(0) = 1.5, and x(10) = 1.

    Source: https://openmdao.github.io/dymos/examples/hypersensitive/hypersensitive.html
    """
    T = 10
    r = np.sqrt(2)  # The solution is x = a * exp(r * t) + b * exp(-r * t).
    a, b = np.linalg.solve(
        np.array([[1, 1], [np.exp(r * T), np.exp(-r * T)]]), np.array([1.5, 1])
    )

    def x_exact(t):
        return a * np.exp(r * t) + b * np.exp(-r * t)

    def u_exact(t):
        return x_exact(t) + r * (a * np.exp(r * t) - b * np.exp(-r * t))

    # On the optimal trajectory, x^2 + u^2 = d(x * u)/dt.
    cost_exact = (x_exact(T) * u_exact(T) - x_exact(0) * u_exact(0)) / 2
    assert cost_exact == pytest.approx(1.6731, abs=1e-4)

    def errors(n_points: int, method: str):
        opti = asb.Opti()
        time = np.linspace(0, T, n_points)
        x = opti.variable(init_guess=np.linspace(1.5, 1, n_points))
        u = opti.variable(init_guess=0, n_vars=n_points)
        opti.constrain_derivative(-x + u, x, with_respect_to=time, method=method)
        opti.subject_to([x[0] == 1.5, x[-1] == 1])
        opti.minimize(
            np.sum(
                np.integrate_discrete_intervals((x**2 + u**2) / 2, time, method=method)
            )
        )
        sol = opti.solve(verbose=False)
        return (
            abs(sol(opti.f) - cost_exact),
            np.max(np.abs(sol(x) - x_exact(time))),
        )

    cost_error_coarse, x_error_coarse = errors(161, "hermite_simpson")
    cost_error_fine, x_error_fine = errors(321, "hermite_simpson")

    assert np.log2(cost_error_coarse / cost_error_fine) > 3.8
    assert np.log2(x_error_coarse / x_error_fine) > 3.8
    assert cost_error_fine < 1e-3 * errors(321, "trapezoidal")[0]


if __name__ == "__main__":
    pytest.main([__file__])
