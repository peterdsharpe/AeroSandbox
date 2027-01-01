import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


def test_simulate_rocket():
    """The rocket equation, with a mass that changes over time: dv = T / mdot * ln(m_0 / m_1)."""
    time = np.linspace(0, 10, 6)
    dyn = asb.DynamicsPointMass1DVertical(
        mass_props=asb.MassProperties(mass=100 - 8 * time),
        z_e=np.zeros(6),
        w_e=-3 * np.ones(6),
    )

    def add_forces(dyn, thrust):
        dyn.add_gravity_force(g=9.81)
        dyn.add_force(Fz=-thrust, axes="earth")

    simulated = dyn.simulate(time, add_forces, {"thrust": 2000})

    climb_rate = 3 + 2000 / 8 * np.log(100 / (100 - 8 * time)) - 9.81 * time
    assert -simulated.w_e == pytest.approx(climb_rate, rel=1e-6)
    assert simulated.mass_props.mass == pytest.approx(100 - 8 * time)
    assert simulated.Fz_e == pytest.approx((100 - 8 * time) * 9.81 - 2000)


def test_simulate_does_not_step_over_a_pulse():
    """A triangular pulse of 1 N for 2 * 0.1 s gives 1 kg a speed of 0.1 m/s, however late it comes."""
    time = np.linspace(0, 100, 1001)
    thrust = np.where(np.arange(1001) == 900, 1.0, 0.0)
    dyn = asb.DynamicsPointMass1DHorizontal(mass_props=asb.MassProperties(mass=1))
    simulated = dyn.simulate(
        time, lambda dyn, thrust: dyn.add_force(Fx=thrust), {"thrust": thrust}
    )
    assert simulated.u_e[-1] == pytest.approx(0.1, rel=1e-6)


def test_simulate_angular_momentum():
    """A spinning rotor makes a body precess: with unit inertias and rotor momentum h, q and r rotate at the rate h."""
    time = np.linspace(0, 1, 11)
    dyn = asb.DynamicsRigidBody3DBodyEuler(
        mass_props=asb.MassProperties(mass=1, Ixx=1, Iyy=1, Izz=1), q=0.1
    )
    dyn.hx_b = 5
    simulated = dyn.simulate(time, lambda dyn: None)
    assert simulated.hx_b == 5
    assert simulated.q == pytest.approx(0.1 * np.cos(5 * time), abs=1e-6)
    assert np.abs(simulated.r) == pytest.approx(
        np.abs(0.1 * np.sin(5 * time)), abs=1e-6
    )


@pytest.mark.parametrize(
    "dynamics_class",
    [
        asb.DynamicsPointMass3DCartesian,
        asb.DynamicsPointMass3DSpeedGammaTrack,
        asb.DynamicsRigidBody3DBodyEuler,
    ],
)
def test_simulate_optimized_trajectory(dynamics_class):
    """
    Throw a ball, with drag, a control, and a wind from the side. The end of the simulated trajectory should
    approach the end of the optimized one with the second order of the trapezoidal method.
    """

    def get_error(n_points):
        opti = asb.Opti()
        time = np.linspace(0, 1, n_points)
        mass_props = asb.MassProperties(mass=1, Ixx=1, Iyy=1, Izz=1)
        names = dynamics_class(mass_props=mass_props).state.keys()
        forward = next(k for k in ("u_e", "u_b", "speed") if k in names)
        dyn = dynamics_class(
            mass_props=mass_props,
            **{
                k: opti.variable(init_guess=10 if k == forward else 0, shape=n_points)
                for k in names
            },
        )
        push = opti.variable(init_guess=0, shape=n_points)

        def add_forces(dyn, push):
            dyn.add_gravity_force()
            dyn.add_force(Fx=-0.02 * dyn.speed**2, axes="wind")
            dyn.add_force(Fz=push, axes="earth")
            dyn.add_force(Fy=2, axes="earth")

        add_forces(dyn, push)
        dyn.constrain_derivatives(opti, time)
        opti.subject_to(
            [getattr(dyn, k)[0] == (10 if k == forward else 0) for k in names]
        )
        opti.subject_to(dyn.z_e[-1] == 0)
        opti.minimize(np.sum(np.integrate_discrete_intervals(push**2, time)))
        sol = opti.solve(verbose=False)

        simulated = sol(dyn).simulate(time, add_forces, {"push": sol(push)})
        assert isinstance(simulated, dynamics_class)
        assert len(simulated) == n_points
        assert simulated.speed[0] == pytest.approx(10)
        assert 0.8 < simulated.y_e[-1] < 1  # Without drag, this is 2 / 2 * 1^2 = 1 m
        errors = [
            (getattr(simulated, k) - getattr(sol(dyn), k))[-1]
            for k in ("x_e", "y_e", "z_e")
        ]
        return np.linalg.norm(np.array(errors))

    coarse, fine = get_error(11), get_error(21)
    assert fine < 0.02
    assert 1.8 < np.log2(coarse / fine) < 2.2


@pytest.mark.parametrize("method, order", [("trapezoidal", 2), ("hermite_simpson", 4)])
def test_simulate_interval_errors(method, order):
    """
    Push a block with drag from rest to rest. With the controls interpolated as `method` assumes, the end of the
    simulation approaches the optimized one at the order of the method; the error of each interval, from its own start,
    at one order more.
    """

    def add_forces(dyn, force):
        dyn.add_force(Fx=force - dyn.u_e**2, axes="earth")

    def get_errors(n_points):
        time = np.linspace(0, 1, n_points)
        opti = asb.Opti()
        force = opti.variable(init_guess=0, shape=n_points)
        dyn = asb.DynamicsPointMass1DHorizontal(
            mass_props=asb.MassProperties(mass=1),
            x_e=opti.variable(init_guess=time),
            u_e=opti.variable(init_guess=1, shape=n_points),
        )
        add_forces(dyn, force)
        dyn.constrain_derivatives(opti, time, method=method)
        opti.subject_to([dyn.x_e[0] == 0, dyn.u_e[0] == 0])
        opti.subject_to([dyn.x_e[-1] == 1, dyn.u_e[-1] == 0])
        opti.minimize(
            np.sum(np.integrate_discrete_intervals(force**2, time, method=method))
        )
        sol = opti.solve(verbose=False)

        simulated = sol(dyn).simulate(
            time, add_forces, {"force": sol(force)}, method=method
        )
        errors = simulated.interval_errors
        # One for each interval, or for each group of three points of "hermite_simpson"
        assert len(errors["x_e"]) == (n_points - 1) // (2 if order == 4 else 1)
        return abs(simulated.x_e[-1] - 1), np.max(np.abs(errors["x_e"]))

    (coarse, coarse_interval), (fine, fine_interval) = get_errors(11), get_errors(21)
    assert order - 0.4 < np.log2(coarse / fine) < order + 0.4
    assert order + 0.5 < np.log2(coarse_interval / fine_interval) < order + 1.3


def test_interval_errors_are_computed_where_read(tmp_path):
    """
    The errors of the intervals take a second simulation, which runs where they are first read, once, with the trajectory
    and controls as given (not as edited since). A copy, a pickle, a file and `==` have the same errors.
    """
    import pickle

    calls = []

    def add_forces(dyn, force):
        calls.append(None)
        dyn.add_force(Fx=force - dyn.u_e**2, axes="earth")

    time = np.linspace(0, 1, 11)
    force = 1.2 + time**2

    def simulate():
        dyn = asb.DynamicsPointMass1DHorizontal(mass_props=asb.MassProperties(mass=1), x_e=time**2 / 2, u_e=1.0 * time)
        return dyn, dyn.simulate(time, add_forces, {"force": force})

    dyn, simulated = simulate()
    after_simulation = len(calls)
    errors = simulated.interval_errors
    assert len(calls) == after_simulation  # Not read yet
    expected = {k: v.copy() for k, v in errors.items()}
    assert len(calls) > after_simulation and list(expected) == ["x_e", "u_e"]
    assert all(np.all(v != 0) for v in expected.values())
    after_errors = len(calls)
    assert np.array_equal(simulated.interval_errors["u_e"], expected["u_e"])
    assert len(calls) == after_errors  # Once

    def same(errors) -> bool:
        return errors.keys() == expected.keys() and all(np.array_equal(errors[k], expected[k]) for k in expected)

    edited_dyn, edited = simulate()
    edited_dyn.u_e[:] = 0
    force[:] = 0
    assert same(edited.interval_errors)
    force[:] = 1.2 + time**2
    assert same(simulate()[1].copy().interval_errors)
    assert same(pickle.loads(pickle.dumps(simulate()[1])).interval_errors)
    simulate()[1].save(tmp_path / "simulated.asb", verbose=False)
    assert same(asb.load(tmp_path / "simulated.asb").interval_errors)
    assert simulate()[1] == simulated


@pytest.mark.parametrize(
    "method",
    ["forward_euler", "trapezoidal", "forward_simpson", "backward_simpson", "cubic"],
)
def test_simulate_follows_the_polynomial_of_the_method(method):
    """
    With a force alone, the speed is the integral of the force as the method takes it, also on an uneven grid, where
    the solver once stepped over the short interval at the end. The force is a list, as users give it.
    """
    time = np.array([0, 0.81839827, 1.65540519, 2])
    force = [1.09371719, 0.88239749, 0.08526672, 1.64013896]
    dyn = asb.DynamicsPointMass1DHorizontal(mass_props=asb.MassProperties(mass=1))
    simulated = dyn.simulate(
        time, lambda dyn, F: dyn.add_force(Fx=F), {"F": force}, method=method
    )
    integrals = np.integrate_discrete_intervals(np.array(force), time, method=method)
    assert simulated.u_e == pytest.approx(np.cumsum([0, *integrals]), abs=1e-7)


def test_simulate_errors():
    def add_forces(dyn):
        dyn.add_force(Fx=np.sqrt(1 - dyn.x_e))

    opti = asb.Opti()
    dyn = asb.DynamicsPointMass1DHorizontal(
        mass_props=asb.MassProperties(mass=1), u_e=opti.variable(init_guess=1)
    )
    with pytest.raises(TypeError, match="must be numbers"):
        dyn.simulate(np.linspace(0, 1, 5), add_forces)

    dyn = asb.DynamicsPointMass1DHorizontal(
        mass_props=asb.MassProperties(mass=1), u_e=1
    )
    with pytest.raises(ValueError, match="increasing"):
        dyn.simulate([0, 1, 1], add_forces)
    with pytest.raises(ValueError, match="`thrust` has 4 values, but `time` has 5"):
        dyn.simulate(
            np.linspace(0, 1, 5),
            lambda dyn, thrust: dyn.add_force(Fx=thrust),
            {"thrust": np.ones(4)},
        )
    thrust = opti.variable(init_guess=1)
    with pytest.raises(TypeError, match="uses an optimization variable"):
        dyn.simulate(np.linspace(0, 1, 5), lambda dyn: dyn.add_force(Fx=thrust))
    with (
        pytest.warns(RuntimeWarning),
        pytest.raises(ValueError, match="NaN or infinite values at time"),
    ):
        dyn.simulate(np.linspace(0, 5, 5), add_forces)


def test_simulate_without_inertia_raises_an_error():
    """This used to fail with "float division by zero"."""
    dyn = asb.DynamicsRigidBody3DBodyEuler(mass_props=asb.MassProperties(mass=1))
    with pytest.raises(ValueError, match="`Ixx` of the `mass_props` is zero"):
        dyn.simulate(np.linspace(0, 1, 3), lambda dyn: dyn.add_gravity_force())
