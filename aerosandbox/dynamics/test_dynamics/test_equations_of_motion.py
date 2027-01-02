import itertools
from typing import Any

import casadi as cas
import numpy as onp
import pandas as pd
import pytest
from scipy import optimize
from scipy.spatial.transform import Rotation

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision

g = 9.81

POINT_MASSES_3D = [
    asb.DynamicsPointMass3DCartesian,
    asb.DynamicsPointMass3DSpeedGammaTrack,
]
RIGID_BODIES_3D = [
    asb.DynamicsRigidBody3DBodyEuler,
    asb.DynamicsRigidBody3DBodyQuaternion,
]
CLASSES_3D = [*POINT_MASSES_3D, *RIGID_BODIES_3D]


def from_euler_angles(dynamics_class):
    """The constructor of a class that takes Euler angles, `phi`, `theta`, and `psi`."""
    if dynamics_class is asb.DynamicsRigidBody3DBodyQuaternion:
        return dynamics_class.from_euler_angles
    return dynamics_class


def make_dyn(dynamics_class, speed, gamma=0, track=0, mass=1, **kwargs):
    """Make a dynamics instance of any class that flies in a given direction, with the nose of a body along it."""
    velocity = Rotation.from_euler("ZY", [track, gamma]).apply([speed, 0, 0])
    states = [*dynamics_class(mass_props=asb.MassProperties(mass=1)).state]
    if "q0" in states:
        states += ["theta", "psi"]
    values = dict(zip(["u_e", "v_e", "w_e"], velocity))
    values |= dict(speed=speed, gamma=gamma, track=track)
    values |= dict(u_b=speed, theta=gamma, psi=track)
    return from_euler_angles(dynamics_class)(
        mass_props=asb.MassProperties(mass=mass, Ixx=1, Iyy=1, Izz=1),
        **{k: v for k, v in values.items() if k in states},
        **kwargs,
    )


@pytest.mark.parametrize("dynamics_class", CLASSES_3D)
def test_convert_axes(dynamics_class):
    """
    All conversions agree with rotation matrices from SciPy, for arrays too. The Euler angles are applied in the order
    yaw, pitch, roll, and the velocity, which is the x-axis of the wind axes, has the components
    V * (cos(alpha) * cos(beta), sin(beta), sin(alpha) * cos(beta)) in body axes. (Etkin and Reid, "Dynamics of Flight")
    """
    V, alpha, beta = 30.0, np.array([10, -35.0]), np.array([-20, 5.0])
    roll, pitch, yaw = np.array([[0.5, -2], [0.3, -1], [-0.7, 2.5]])
    is_rigid = dynamics_class in RIGID_BODIES_3D
    rates = dict(p=0, q=0, r=0)
    if is_rigid:
        rates = dict(p=0.1, q=0.2, r=0.3)
        states = dict(
            u_b=V * np.cosd(alpha) * np.cosd(beta),
            v_b=V * np.sind(beta),
            w_b=V * np.sind(alpha) * np.cosd(beta),
            **dict(phi=roll, theta=pitch, psi=yaw, **rates),
        )
    elif dynamics_class is asb.DynamicsPointMass3DCartesian:
        states = dict(
            u_e=V * np.cos(pitch) * np.cos(yaw),
            v_e=V * np.cos(pitch) * np.sin(yaw),
            w_e=-V * np.sin(pitch),
            **dict(alpha_deg=alpha, beta_deg=beta, bank=roll),
        )
    else:
        states = dict(speed=V, gamma=pitch, track=yaw)
        states |= dict(alpha_deg=alpha, beta_deg=beta, bank=roll)
    dyn = from_euler_angles(dynamics_class)(
        asb.MassProperties(mass=1, Ixx=1, Iyy=1, Izz=1), z_e=-500, **states
    )
    if is_rigid:
        assert np.array([dyn.phi, dyn.theta, dyn.psi]) == pytest.approx(
            np.array([roll, pitch, yaw])
        )

    ### The operating point, which the aerodynamics use
    op_point = dyn.op_point
    assert op_point.velocity == pytest.approx(V)
    assert op_point.alpha_deg == pytest.approx(alpha)
    assert op_point.beta_deg == pytest.approx(beta)
    assert op_point.atmosphere.altitude == 500
    assert {k: getattr(op_point, k) for k in rates} == rates

    ### The airplane flies along the x-axis of the wind axes
    velocity = dyn.convert_axes(V, 0, 0, "wind", "earth")
    derivatives = dyn.state_derivatives()
    for name, component in zip(["x_e", "y_e", "z_e"], velocity):
        assert derivatives[name] == pytest.approx(component)

    all_axes = ["geometry", "body", "wind", "stability", "earth"]
    vector = np.array([1.0, 2.0, 3.0])
    for i in range(2):
        attitude = Rotation.from_euler("ZYX", [yaw[i], pitch[i], roll[i]]).as_matrix()
        wind_to_body = Rotation.from_euler("YZ", [-alpha[i], beta[i]], degrees=True)
        to_body = dict(
            body=np.eye(3),
            geometry=np.diag([-1, 1, -1]),
            stability=Rotation.from_euler("Y", -alpha[i], degrees=True).as_matrix(),
            wind=wind_to_body.as_matrix(),
        )
        # The attitude of a point mass is that of its wind axes
        to_body["earth"] = to_body["body" if is_rigid else "wind"] @ attitude.T

        for a, b in itertools.product(all_axes, repeat=2):
            result = [np.broadcast_to(x, 2)[i] for x in dyn.convert_axes(*vector, a, b)]
            expected = to_body[b].T @ to_body[a] @ vector
            assert result == pytest.approx(expected, abs=1e-12), (a, b)


@pytest.mark.parametrize(
    "dynamics_class",
    [
        asb.DynamicsPointMass2DCartesian,
        asb.DynamicsPointMass2DSpeedGamma,
        asb.DynamicsRigidBody2DBody,
        *CLASSES_3D,
    ],
)
def test_cannonball(dynamics_class):
    """
    A ball that is thrown up at 45 degrees. Without drag, it follows a parabola, and its energy stays constant.

    With drag, D = k V^2, there is no closed form in time. But the slope p = tan(gamma) falls at the rate g / u, with the
    horizontal speed u, which gives du / u^3 = k / (m g) * sqrt(1 + p^2) dp. The integral of this is

        1 / u^2 = 1 / u_0^2 + k / (m g) * (F(p_0) - F(p)), with F(p) = p sqrt(1 + p^2) + asinh(p)
    """
    time = np.linspace(0, 10, 11)
    dyn = make_dyn(dynamics_class, 100 * 2**0.5, np.pi / 4)

    ball = dyn.simulate(time, lambda dyn: dyn.add_gravity_force())
    assert ball.x_e == pytest.approx(100 * time)
    assert ball.altitude == pytest.approx(100 * time - g * time**2 / 2, abs=1e-4)
    assert ball.speed == pytest.approx(np.sqrt(100**2 + (100 - g * time) ** 2))
    assert ball.kinetic_energy + ball.potential_energy == pytest.approx(100**2)

    k = 0.5 * 1.225 * 0.1**2

    def add_forces(dyn):
        dyn.add_gravity_force()
        dyn.add_force(Fx=-k * dyn.speed**2, axes="wind")

    ball = dyn.simulate(time, add_forces)
    u, _, w = ball.convert_axes(ball.speed, 0, 0, "wind", "earth")
    p = -w / u

    def F(p):
        return p * np.sqrt(1 + p**2) + np.arcsinh(p)

    assert 1 / u**2 == pytest.approx(1 / 100**2 + k / g * (F(1) - F(p)), rel=1e-6)
    assert ball.x_e[-1] == pytest.approx(277.577444, abs=1e-4)  # By SciPy's `solve_ivp`
    assert ball.z_e[-1] == pytest.approx(3.172273, abs=1e-4)


@pytest.mark.parametrize("dynamics_class", CLASSES_3D)
def test_climbing_turn(dynamics_class):
    """
    A steady climbing turn follows a helix. The lift is L = m g cos(gamma) / cos(bank), and the turn rate is
    g tan(bank) / V, to the right for a positive bank angle.
    """
    V, gamma, bank, mass = 20.0, 0.2, 0.7, 3.0
    turn_rate = g * np.tan(bank) / V
    time = np.linspace(0, 1.5 * np.pi / turn_rate, 7)

    if dynamics_class in RIGID_BODIES_3D:
        # The rates are the components of the turn rate, which is about the vertical axis, in body axes. With equal
        # moments of inertia, such a rotation needs no moment.
        kwargs = dict(
            phi=bank,
            p=-turn_rate * np.sin(gamma),
            q=turn_rate * np.cos(gamma) * np.sin(bank),
            r=turn_rate * np.cos(gamma) * np.cos(bank),
        )
    else:
        kwargs = dict(bank=bank, alpha_deg=5)
    dyn = make_dyn(dynamics_class, V, gamma, mass=mass, **kwargs)

    def add_forces(dyn):
        dyn.add_gravity_force()
        dyn.add_force(
            Fx=mass * g * np.sin(gamma),  # Thrust minus drag
            Fz=-mass * g * np.cos(gamma) / np.cos(bank),
            axes="wind",
        )

    flight = dyn.simulate(time, add_forces)
    radius = V * np.cos(gamma) / turn_rate
    assert flight.x_e == pytest.approx(radius * np.sin(turn_rate * time), abs=1e-4)
    assert flight.y_e == pytest.approx(
        radius * (1 - np.cos(turn_rate * time)), abs=1e-4
    )
    assert flight.altitude == pytest.approx(V * np.sin(gamma) * time, abs=1e-4)
    assert flight.speed == pytest.approx(V)


@pytest.mark.parametrize("dynamics_class", POINT_MASSES_3D)
def test_helix(dynamics_class):
    """With only a side force, which is horizontal without bank, the flight path is a helix as well."""
    time = np.linspace(0, 2 * np.pi, 9)
    dyn = make_dyn(dynamics_class, 10.0, np.arctan2(6, 8))
    flight = dyn.simulate(time, lambda dyn: dyn.add_force(Fy=8, axes="wind"))
    assert flight.x_e == pytest.approx(8 * np.sin(time), abs=1e-5)
    assert flight.y_e == pytest.approx(8 * (1 - np.cos(time)), abs=1e-5)
    assert flight.z_e == pytest.approx(-6 * time, abs=1e-5)


def get_inertia_in_body_axes(mass_props):
    """`MassProperties` are in geometry axes, where x points aft and z points up."""
    rotation = np.diag([-1, 1, -1])
    return rotation @ mass_props.inertia_tensor @ rotation


@pytest.mark.parametrize("dynamics_class", RIGID_BODIES_3D)
def test_momentum_of_a_tumbling_body(dynamics_class):
    """
    Newton's and Euler's laws, in the inertial axes: the momentum changes with the force, and the angular momentum with
    the moment. Here, for a body that tumbles, with all products of inertia and with spinning rotors. Without a force and
    a moment, the kinetic energy stays constant too. (The rotors keep their speed relative to the body.)
    """
    mass_props = asb.MassProperties(
        mass=2, Ixx=1.0, Iyy=2.0, Izz=2.5, Ixy=-0.2, Iyz=0.3, Ixz=0.4
    )
    inertia = get_inertia_in_body_axes(mass_props)
    rotors = np.array([0.5, -0.7, 0.3])
    time = np.linspace(0, 2, 9)

    def simulate(force, moment):
        dyn = from_euler_angles(dynamics_class)(
            mass_props,
            **dict(x_e=1, y_e=2, z_e=3, u_b=4, v_b=-3, w_b=2),
            **dict(phi=0.4, theta=0.3, psi=-0.6, p=0.8, q=-0.5, r=1.1),
        )
        dyn.hx_b, dyn.hy_b, dyn.hz_b = rotors

        def add_forces(dyn):
            dyn.add_force(*force, axes="earth")
            dyn.add_moment(*moment, axes="earth")

        dyn = dyn.simulate(time, add_forces)
        velocity = np.array(
            dyn.convert_axes(dyn.u_b, dyn.v_b, dyn.w_b, "body", "earth")
        )
        rates = np.array([dyn.p, dyn.q, dyn.r])
        angular_momentum = inertia @ rates + rotors[:, None]
        return (
            dyn,
            velocity,
            np.array(dyn.convert_axes(*angular_momentum, "body", "earth")),
        )

    for force, moment in [
        (np.zeros(3), np.zeros(3)),
        (np.array([3.0, -2.0, 1.0]), np.array([0.2, 0.3, -0.4])),
    ]:
        dyn, velocity, angular_momentum = simulate(force, moment)
        assert np.ptp(dyn.phi) > 1 and np.ptp(dyn.q) > 0.3  # It does tumble
        v0, h0 = velocity[:, [0]], angular_momentum[:, [0]]
        assert velocity == pytest.approx(v0 + np.outer(force, time) / 2, abs=1e-5)
        assert angular_momentum == pytest.approx(h0 + np.outer(moment, time), abs=1e-5)
        position = np.array([dyn.x_e, dyn.y_e, dyn.z_e])
        assert position == pytest.approx(
            np.array([[1], [2], [3]])
            + v0 * time
            + np.outer(force, time**2) / 2 / mass_props.mass,
            abs=1e-5,
        )
        if np.all(force == 0):
            assert dyn.kinetic_energy == pytest.approx(dyn.kinetic_energy[0])
        if dynamics_class is asb.DynamicsRigidBody3DBodyQuaternion:
            norm = dyn.q0**2 + dyn.q1**2 + dyn.q2**2 + dyn.q3**2
            assert norm == pytest.approx(1, abs=1e-7)


def get_body_axes_in_earth_axes(dyn):
    """The rotation matrix from body axes to Earth axes, of shape (n, 3, 3): its columns are the body axes."""
    axes = [
        np.stack(dyn.convert_axes(*axis, "body", "earth"), axis=-1)
        for axis in np.eye(3)
    ]
    return np.stack(axes, axis=-1)


def test_quaternion_follows_the_euler_angles():
    """
    Away from a pitch of ±90°, a body with a quaternion flies as one with Euler angles, to the rounding of the
    integration: with forces in wind and Earth axes, and moments from the Euler angles that it computes.
    """
    mass_props = asb.MassProperties(
        mass=2, Ixx=1.0, Iyy=2.0, Izz=2.5, Ixy=-0.2, Iyz=0.3, Ixz=0.4
    )
    time = np.linspace(0, 3, 31)
    initial = dict(x_e=1.0, y_e=2.0, z_e=-30.0, u_b=20.0, v_b=-1.0, w_b=2.0)
    initial |= dict(phi=0.4, theta=0.3, psi=-0.6, p=0.5, q=-0.3, r=0.2)

    def add_forces(dyn):
        dyn.add_gravity_force()
        lift = 0.05 * dyn.speed**2 * np.radians(dyn.alpha_deg + 5)
        dyn.add_force(Fx=-0.002 * dyn.speed**2, Fz=-lift, axes="wind")
        dyn.add_moment(Mx=-dyn.phi - dyn.p, My=-dyn.theta - dyn.q, Mz=-dyn.r, axes="body")

    euler = asb.DynamicsRigidBody3DBodyEuler(mass_props, **initial)
    quaternion = asb.DynamicsRigidBody3DBodyQuaternion.from_euler_angles(
        mass_props, **initial
    )
    euler, quaternion = [dyn.simulate(time, add_forces) for dyn in (euler, quaternion)]

    assert np.max(np.abs(euler.theta)) < 1  # Away from the singularity
    assert np.ptp(euler.phi) > 0.3 and np.ptp(euler.psi) > 0.3
    for name in [*euler.state, *euler.control_variables]:
        assert getattr(quaternion, name) == pytest.approx(
            getattr(euler, name), rel=1e-6, abs=1e-6
        ), name


def test_quaternion_tumbles_through_the_vertical():
    """
    A body of equal moments of inertia keeps its angular velocity, and turns about a fixed axis: R(t) = R(0) exp(t [w]x).
    Here, its nose passes straight up at t = 2 s, and the quaternion follows the exact rotation through it. Straight up,
    the rates of the Euler angles are 0 / 0, and those of `DynamicsRigidBody3DBodyEuler` turn the body the wrong way.
    """
    mass_props = asb.MassProperties(mass=1, Ixx=1, Iyy=1, Izz=1)
    rates = dict(p=0.2, q=1.0, r=0.5)
    time = np.linspace(0, 4, 41)
    up = Rotation.from_euler("Y", np.pi / 2).as_matrix()
    turn = Rotation.from_rotvec(onp.outer(time - 2, list(rates.values()))).as_matrix()
    exact = up @ turn

    flight = asb.DynamicsRigidBody3DBodyQuaternion.from_rotation_matrix(
        mass_props, exact[0], **rates
    ).simulate(time, lambda dyn: None)
    assert get_body_axes_in_earth_axes(flight) == pytest.approx(exact, abs=1e-6)
    assert flight.theta[20] == pytest.approx(np.pi / 2, abs=1e-6)

    def rate_of_attitude(dyn, step=1e-6):
        """dR/dt, by central differences along the derivatives of the states of the attitude."""
        derivatives = dyn.state_derivatives()
        names = [
            k for k in dyn.state if k in ("q0", "q1", "q2", "q3", "phi", "theta", "psi")
        ]
        ahead, behind = [
            dyn.get_new_instance_with_state(
                {k: dyn.state[k] + sign * step * derivatives[k] for k in names}
            )
            for sign in (1, -1)
        ]
        return (
            get_body_axes_in_earth_axes(ahead) - get_body_axes_in_earth_axes(behind)
        ) / (2 * step)

    p, q, r = rates.values()
    expected = up @ onp.array([[0, -r, q], [r, 0, -p], [-q, p, 0]])  # R [w]x
    quaternion = asb.DynamicsRigidBody3DBodyQuaternion.from_euler_angles(
        mass_props, theta=np.pi / 2, **rates
    )
    euler = asb.DynamicsRigidBody3DBodyEuler(mass_props, theta=np.pi / 2, **rates)
    assert rate_of_attitude(quaternion) == pytest.approx(expected, abs=1e-6)
    assert np.max(np.abs(rate_of_attitude(euler) - expected)) > 0.1


def test_quaternion_from_euler_angles_and_rotation_matrices():
    """
    Both constructors give SciPy's quaternion (or its negative, the same attitude), and the Euler angles back. Along a
    trajectory, `from_rotation_matrix()` gives no jumps from q to -q, so that it is a good initial guess.
    """
    rng = onp.random.default_rng(0)
    phi, psi = rng.uniform(-3, 3, (2, 50))
    theta = rng.uniform(-1.5, 1.5, 50)
    expected = Rotation.from_euler("ZYX", onp.stack([psi, theta, phi], axis=1))
    expected = expected.as_quat()[:, [3, 0, 1, 2]].T  # Scalar last in SciPy
    matrices = np.rotation_matrix_from_euler_angles(phi, theta, psi)

    by_angles = asb.DynamicsRigidBody3DBodyQuaternion.from_euler_angles(
        phi=phi, theta=theta, psi=psi
    )
    by_matrix = asb.DynamicsRigidBody3DBodyQuaternion.from_rotation_matrix(rotation_matrix=matrices)
    # `mass_props` first, as in `from_euler_angles()`: the other order is an error that says so
    with pytest.raises(TypeError, match="takes `mass_props` first"):
        asb.DynamicsRigidBody3DBodyQuaternion.from_rotation_matrix(matrices)
    for dyn in (by_angles, by_matrix):
        quaternion = onp.array([dyn.q0, dyn.q1, dyn.q2, dyn.q3])
        assert onp.abs(onp.sum(quaternion * expected, axis=0)) == pytest.approx(1)
        assert onp.array([dyn.phi, dyn.theta, dyn.psi]) == pytest.approx(
            onp.array([phi, theta, psi])
        )
        assert get_body_axes_in_earth_axes(dyn) == pytest.approx(matrices)

    for shape in [(3, 3, 2, 2), (3,), (3, 3, 50)]:  # Only (3, 3) or (N, 3, 3), not the points last
        with pytest.raises(ValueError, match="shape"):
            asb.DynamicsRigidBody3DBodyQuaternion.from_rotation_matrix(rotation_matrix=onp.ones(shape))
    # Three points in the layout of 4.6, with the points last, have the right shape, but are no rotations
    with pytest.raises(ValueError, match="not a rotation"):
        asb.DynamicsRigidBody3DBodyQuaternion.from_rotation_matrix(rotation_matrix=onp.moveaxis(matrices[:3], 0, -1))

    # Half turns about each axis, where q0 = 0
    for i in range(3):
        dyn = asb.DynamicsRigidBody3DBodyQuaternion.from_rotation_matrix(
            None, 2 * onp.outer(onp.eye(3)[i], onp.eye(3)[i]) - onp.eye(3)
        )
        assert [dyn.q0, dyn.q1, dyn.q2, dyn.q3] == pytest.approx(onp.eye(4)[i + 1])

    # Two full turns in yaw: q goes on to -q, and back
    psi = np.linspace(0, 4 * np.pi, 101)
    by_angles = asb.DynamicsRigidBody3DBodyQuaternion.from_euler_angles(psi=psi)
    by_matrix = asb.DynamicsRigidBody3DBodyQuaternion.from_rotation_matrix(
        rotation_matrix=np.rotation_matrix_from_euler_angles(0 * psi, 0 * psi, psi)
    )
    for name in ("q0", "q3"):
        assert getattr(by_matrix, name) == pytest.approx(getattr(by_angles, name))
    assert by_angles.q3 == pytest.approx(np.sin(psi / 2))


def test_quaternion_flip_in_an_optimization():
    """
    Turn a body of unit inertias by half a turn in pitch, from rest to rest in T = 2 s, with the least integral of the
    squared moment. It turns about its y-axis, by the angle pi (3 s^2 - 2 s^3) with s = t / T, which costs
    12 pi^2 / T^3. On the way, it passes a pitch of 90°. Its end is given by three components of the quaternion, and
    the guess says which way round it turns. `simulate()` flies the optimal moments to the same end.
    """
    n, duration = 41, 2.0
    time = np.linspace(0, duration, n)
    guess = asb.DynamicsRigidBody3DBodyQuaternion.from_euler_angles(
        theta=np.linspace(0, np.pi, n)
    )

    opti = asb.Opti()
    attitude = {
        name: opti.variable(init_guess=getattr(guess, name) * onp.ones(n))
        for name in ("q0", "q1", "q2", "q3")
    }
    dyn = asb.DynamicsRigidBody3DBodyQuaternion(
        mass_props=asb.MassProperties(mass=1, Ixx=1, Iyy=1, Izz=1),
        **attitude,
        p=opti.variable(init_guess=0, shape=n),
        q=opti.variable(init_guess=np.pi / duration, shape=n),
        r=opti.variable(init_guess=0, shape=n),
    )
    moments = {
        name: opti.variable(init_guess=0, shape=n) for name in ("Mx", "My", "Mz")
    }

    def add_moments(dyn, Mx, My, Mz):
        dyn.add_moment(Mx=Mx, My=My, Mz=Mz, axes="body")

    add_moments(dyn, **moments)
    dyn.constrain_derivatives(opti, time, which=[*attitude, "p", "q", "r"])
    opti.subject_to([dyn.q0[0] == 1, dyn.q1[0] == 0, dyn.q2[0] == 0, dyn.q3[0] == 0])
    opti.subject_to([dyn.q0[-1] == 0, dyn.q1[-1] == 0, dyn.q3[-1] == 0])
    opti.subject_to([dyn.p[[0, -1]] == 0, dyn.q[[0, -1]] == 0, dyn.r[[0, -1]] == 0])
    cost = sum(
        np.sum(np.integrate_discrete_intervals(M**2, time)) for M in moments.values()
    )
    opti.minimize(cost)
    sol = opti.solve(verbose=False)

    flip = sol(dyn)
    assert sol(cost) == pytest.approx(12 * np.pi**2 / duration**3, rel=0.01)
    assert flip.q2[-1] == pytest.approx(1, abs=1e-3)  # Nose up, as the guess turns
    assert np.max(flip.theta) == pytest.approx(np.pi / 2, abs=0.01)
    assert np.abs(flip.p).max() < 1e-6 and np.abs(flip.r).max() < 1e-6

    controls = {name: sol(M) for name, M in moments.items()}
    simulated = flip.simulate(time, add_moments, controls)
    assert get_body_axes_in_earth_axes(simulated[-1]) == pytest.approx(
        onp.diag([-1, 1, -1]),
        abs=5e-3,  # The error of the trapezoidal rule
    )


def test_quaternion_with_jax():
    """
    JAX compiles the equations of motion, with NumPy's values. The attitude is that of q / |q|, so its derivatives along
    q are zero.
    """
    jax = pytest.importorskip("jax")
    x0 = [10, 0.9, 0.3, 0.1, 0.2, 0.2, 0.1, -0.3]

    def f(x):
        dyn = asb.DynamicsRigidBody3DBodyQuaternion(
            asb.MassProperties(mass=2, Ixx=1, Iyy=2, Izz=3),
            **dict(zip(["u_b", "q0", "q1", "q2", "q3", "p", "q", "r"], x)),
        )
        dyn.add_gravity_force()
        dyn.add_moment(1, 2, 3, axes="earth")
        return [*dyn.state_derivatives().values(), dyn.phi, dyn.theta, dyn.psi]

    with jax_in_double_precision():
        values = jax.jit(lambda x: jax.numpy.stack(f(x)))(jax.numpy.array(x0))
        jacobian = jax.jacfwd(lambda x: jax.numpy.stack(f(x)))(jax.numpy.array(x0))
    expected = [np.broadcast_to(v, ()) for v in f(onp.array(x0, dtype=float))]
    assert onp.array(values) == pytest.approx(onp.array(expected, dtype=float))
    along_q = onp.array(jacobian)[:, 1:5] @ onp.array(x0[1:5])
    assert onp.delete(along_q, [6, 7, 8, 9]) == pytest.approx(
        0, abs=1e-12
    )  # All but dq/dt


@pytest.mark.parametrize(
    "reduced_class, full_class, states",
    [
        (
            asb.DynamicsPointMass1DHorizontal,
            asb.DynamicsPointMass3DCartesian,
            dict(x_e=1, u_e=3),
        ),
        (
            asb.DynamicsPointMass1DVertical,
            asb.DynamicsPointMass3DCartesian,
            dict(z_e=-2, w_e=3),
        ),
        (
            asb.DynamicsPointMass2DCartesian,
            asb.DynamicsPointMass3DCartesian,
            dict(x_e=1, z_e=-2, u_e=3, w_e=-4, alpha_deg=5),
        ),
        (
            asb.DynamicsPointMass2DSpeedGamma,
            asb.DynamicsPointMass3DSpeedGammaTrack,
            dict(x_e=1, z_e=-2, speed=3, gamma=0.4, alpha_deg=5),
        ),
        (
            asb.DynamicsRigidBody2DBody,
            asb.DynamicsRigidBody3DBodyEuler,
            dict(x_e=1, z_e=-2, u_b=3, w_b=-4, theta=0.5, q=0.6),
        ),
    ],
)
def test_fewer_dimensions(reduced_class, full_class, states):
    """The classes in 1D and 2D are special cases of those in 3D: what they leave out is zero, and stays so."""
    assert reduced_class().mass_props.mass == full_class().mass_props.mass == 0

    dyns = []
    for dynamics_class in (reduced_class, full_class):
        dyn = dynamics_class(asb.MassProperties(mass=2, Ixx=1, Iyy=2, Izz=3), **states)
        dyn.add_gravity_force()
        dyn.add_force(Fx=1, Fz=-3, axes="body")
        if "q" in states:
            dyn.add_moment(My=4)
        dyns.append(dyn)
    reduced, full = dyns

    for name, value in (full.state | full.control_variables).items():
        assert getattr(reduced, name) == pytest.approx(value), name
        if name not in reduced.state | reduced.control_variables:
            assert value == pytest.approx(0, abs=1e-12) or len(reduced.state) == 2

    derivatives = reduced.state_derivatives()
    assert list(derivatives) == list(reduced.state)
    for name, value in full.state_derivatives().items():
        if name in derivatives:
            assert derivatives[name] == pytest.approx(value), name
        elif len(reduced.state) > 2:
            assert value == pytest.approx(0, abs=1e-12), name


@pytest.mark.parametrize("dynamics_class", CLASSES_3D)
def test_forces_and_moments_as_vectors(dynamics_class):
    """
    A vector of shape (..., 3), such as `aero["F_w"]` of a batch, goes in whole, by name. By position, the components
    can only be numbers: `*aero["F_w"]` of a batch of three points, or of one, passes the points as the components,
    which looks just like a valid call with arrays, so arrays by position raise an error that says what to write.
    """

    def derivatives(add) -> onp.ndarray:
        dyn = make_dyn(dynamics_class, speed=20, gamma=0.1, z_e=np.array([-100.0, -200, -300]))
        add(dyn)
        return np.stack(np.broadcast_arrays(*dyn.state_derivatives().values()))

    F = np.array([[1.0, 2, 3], [4, 5, 6], [7, 8, 9]])  # A vector at each of three points
    expected = derivatives(lambda dyn: dyn.add_force(Fx=F[:, 0], Fy=F[:, 1], Fz=F[:, 2], axes="wind"))
    assert derivatives(lambda dyn: dyn.add_force(force=F, axes="wind")) == pytest.approx(expected)
    one = derivatives(lambda dyn: dyn.add_force(Fx=1.0, Fy=2.0, Fz=3.0, axes="wind"))
    assert derivatives(lambda dyn: dyn.add_force(*F[0], axes="wind")) == pytest.approx(one)  # As in 4.x
    assert derivatives(lambda dyn: dyn.add_force(force=[1.0, 2, 3], axes="wind")) == pytest.approx(one)
    assert derivatives(lambda dyn: dyn.add_force(1.0, 2.0, 3.0, force=None, axes="wind")) == pytest.approx(one)
    table = pd.DataFrame(F, columns=["Fx", "Fy", "Fz"])  # Of pandas, as users pass data
    assert derivatives(lambda dyn: dyn.add_force(force=table, axes="wind")) == pytest.approx(expected)
    assert derivatives(lambda dyn: dyn.add_force(force=table.iloc[0], axes="wind")) == pytest.approx(one)

    for vectors in (F, F[:1]):
        with pytest.raises(
            TypeError,
            match=r'add_force\(force=aero\["F_w"\], axes="wind"\)`, or .* `add_force\(Fx=\.\.\., Fy=\.\.\., Fz=\.\.\., axes="wind"\)`',
        ):
            derivatives(lambda dyn: dyn.add_force(*vectors, axes="wind"))
    with pytest.raises(TypeError, match="either `force` or its components"):
        derivatives(lambda dyn: dyn.add_force(force=F, Fz=1, axes="wind"))
    # A list is one vector [x, y, z], whose components may be arrays, as in 4.x
    assert derivatives(lambda dyn: dyn.add_force(force=[F[:, 0], F[:, 1], F[:, 2]], axes="wind")) == pytest.approx(expected)
    with pytest.raises(ValueError, match=r"of shape \(3, 2\), but vectors are arrays of shape \(\.\.\., 3\)"):
        derivatives(lambda dyn: dyn.add_force(force=F[:, :2], axes="wind"))
    with pytest.raises(TypeError, match=r"give `axes` by name, such as `axes=\.\.\.`"):
        derivatives(lambda dyn: dyn.add_force(1, 2, 3, "wind"))

    if dynamics_class in RIGID_BODIES_3D:
        M = F / 10
        expected = derivatives(lambda dyn: dyn.add_moment(Mx=M[:, 0], My=M[:, 1], Mz=M[:, 2], axes="stability"))
        assert derivatives(lambda dyn: dyn.add_moment(moment=M, axes="stability")) == pytest.approx(expected)
        with pytest.raises(TypeError, match=r"`add_moment\(moment=M, axes=\"stability\"\)`"):
            derivatives(lambda dyn: dyn.add_moment(*M, axes="stability"))


def test_minimum_time_block_move():
    """Move 1 kg by 1 m, from rest to rest, with at most 1 N: push for 1 s, then brake for 1 s."""
    opti = asb.Opti()
    n = 41
    duration = opti.variable(init_guess=1, lower=0)
    time = np.linspace(0, duration, n)
    dyn = asb.DynamicsPointMass1DHorizontal(
        mass_props=asb.MassProperties(mass=1),
        x_e=opti.variable(init_guess=np.linspace(0, 1, n)),
        u_e=opti.variable(init_guess=1, shape=n),
    )
    force = opti.variable(
        init_guess=np.linspace(1, -1, n), lower=-1, upper=1
    )
    dyn.add_force(Fx=force)
    dyn.constrain_derivatives(opti=opti, time=time)
    opti.subject_to(
        [dyn.x_e[0] == 0, dyn.x_e[-1] == 1, dyn.u_e[0] == 0, dyn.u_e[-1] == 0]
    )
    opti.minimize(duration)
    sol = opti.solve(verbose=False)

    assert sol(duration) == pytest.approx(2, rel=2e-3)
    assert np.max(sol(dyn.u_e)) == pytest.approx(1, rel=0.03)
    assert sol(force)[: n // 2 - 1] == pytest.approx(1, abs=1e-3)
    assert sol(force)[n // 2 + 2 :] == pytest.approx(-1, abs=1e-3)


def test_rocket():
    """
    The least fuel to bring a rocket of 500 t to 100 km in 100 s, with a specific impulse of 300 s and at most four
    times its weight in thrust: full thrust, then none. For a burn time t_b, with the exhaust speed c and the final mass m_1,

        h = c t_b (1 - m_1 / (m_0 - m_1) ln(m_0 / m_1)) + c ln(m_0 / m_1) (t - t_b) - g t^2 / 2
    """
    m_0, h, duration = 500e3, 100e3, 100.0
    c, thrust_max = 300 * g, 4 * m_0 * g

    def final_mass(burn_time):
        return m_0 - thrust_max / c * burn_time

    def final_altitude(burn_time):
        m_1 = final_mass(burn_time)
        log = np.log(m_0 / m_1)
        return (
            c * burn_time * (1 - m_1 / (m_0 - m_1) * log)
            + c * log * (duration - burn_time)
            - g * duration**2 / 2
        )

    burn_time = optimize.brentq(lambda t: final_altitude(t) - h, 1, 70)

    opti = asb.Opti()
    n = 81
    time = np.linspace(0, duration, n)
    dyn = asb.DynamicsPointMass1DVertical(
        mass_props=asb.MassProperties(mass=opti.variable(init_guess=m_0, shape=n)),
        z_e=opti.variable(init_guess=np.linspace(0, -h, n)),
        w_e=opti.variable(init_guess=-h / duration, shape=n),
    )
    thrust = opti.variable(
        init_guess=g * m_0, shape=n, lower=0, upper=thrust_max
    )
    dyn.add_gravity_force()
    dyn.add_force(Fz=-thrust)
    dyn.constrain_derivatives(opti=opti, time=time)
    mass = dyn.mass_props.mass
    opti.constrain_derivative(
        derivative=-thrust / c, variable=mass, with_respect_to=time
    )
    opti.subject_to(
        [dyn.z_e[0] == 0, dyn.w_e[0] == 0, mass[0] == m_0, dyn.z_e[-1] == -h]
    )
    opti.maximize(mass[-1])
    sol = opti.solve(verbose=False)

    assert sol(mass)[-1] == pytest.approx(final_mass(burn_time), rel=0.01)
    assert sol(thrust)[0] == pytest.approx(thrust_max, rel=1e-3)
    assert sol(thrust)[-1] == pytest.approx(0, abs=1e-3 * thrust_max)


@pytest.mark.parametrize("backend", ["numpy", "casadi"])
def test_energy(backend):
    """
    Point masses used to raise an error for `kinetic_energy`, and the energy of the rotation, w^T I w / 2, used to miss the
    products of inertia.
    """
    speed, p, q, r = values = [3.0, 0.3, -0.7, 1.1]
    if backend == "casadi":
        symbols = cas.MX.sym("x", 4)
        speed, p, q, r = [symbols[i] for i in range(4)]

    point = asb.DynamicsPointMass1DVertical(
        mass_props=asb.MassProperties(mass=2), z_e=-10, w_e=speed
    )
    mass_props = asb.MassProperties(
        mass=2, Ixx=1.0, Iyy=2.0, Izz=3.0, Ixy=0.1, Iyz=0.2, Ixz=0.3
    )
    body = asb.DynamicsRigidBody3DBodyEuler(mass_props, u_b=speed, p=p, q=q, r=r)
    energies = [
        point.kinetic_energy,
        body.translational_kinetic_energy,
        body.rotational_kinetic_energy,
        body.kinetic_energy,
    ]
    if backend == "casadi":
        energies = [
            float(e) for e in cas.Function("f", [symbols], energies)(onp.array(values))
        ]

    rates = np.array(values[1:])
    rotational = rates @ get_inertia_in_body_axes(mass_props) @ rates / 2
    assert energies == pytest.approx([9, 9, rotational, 9 + rotational])
    assert point.rotational_kinetic_energy == 0
    assert point.potential_energy == pytest.approx(2 * g * 10)


@pytest.mark.parametrize("dynamics_class", RIGID_BODIES_3D)
def test_added_mass(dynamics_class):
    """
    With `added_mass`, the accelerations are (M + M_a)^-1 M times those without it: only the terms of the accelerations
    get the air's mass. Also for a batch, in an optimization, and where `dyn[i]` selects a point.
    """
    rng = onp.random.default_rng(0)
    root = rng.normal(size=(6, 6))
    added = root @ root.T / 6 + onp.eye(6)
    mass_props = asb.MassProperties(mass=2.0, Ixx=0.5, Iyy=0.8, Izz=1.1, Ixz=0.05, Ixy=0.02)
    state: dict[str, Any] = dict(u_b=np.array([10.0, 12.0]), v_b=1.0, w_b=0.5, p=0.3, q=-0.2, r=0.1)

    def accelerations(**kwargs):
        dyn = from_euler_angles(dynamics_class)(mass_props=mass_props, theta=0.2, **state, **kwargs)
        dyn.add_force(Fx=3.0, Fy=-1.0, Fz=np.array([-19.0, -20.0]), axes="body")
        dyn.add_moment(Mx=0.4, My=-0.3, Mz=0.2, axes="body")
        dyn.hx_b = 0.05  # A propeller
        rates = dyn.state_derivatives()
        return dyn, onp.stack(onp.broadcast_arrays(*[rates[k] for k in ("u_b", "v_b", "w_b", "p", "q", "r")]), -1)

    rigid = onp.zeros((6, 6))
    rigid[:3, :3] = 2 * onp.eye(3)
    rigid[3:, 3:] = [[0.5, -0.02, 0.05], [-0.02, 0.8, 0], [0.05, 0, 1.1]]
    _, without = accelerations()
    dyn, with_air = accelerations(added_mass=added)
    assert with_air == pytest.approx(onp.linalg.solve(rigid + added, (rigid @ without.T)).T, rel=1e-12)
    assert onp.all(dyn[1].added_mass == added) and dyn[1].u_b == 12.0

    opti = asb.Opti()  # A variable's equations are the same
    u = opti.variable(init_guess=onp.array([10.0, 12.0]))
    state["u_b"] = u
    opti.subject_to(u == onp.array([10.0, 12.0]))
    assert opti.solve(verbose=False)(accelerations(added_mass=added)[1]) == pytest.approx(with_air, rel=1e-10)
