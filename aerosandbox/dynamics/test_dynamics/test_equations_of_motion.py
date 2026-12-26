import itertools

import casadi as cas
import numpy as onp
import pytest
from scipy import optimize
from scipy.spatial.transform import Rotation

import aerosandbox as asb
import aerosandbox.numpy as np

g = 9.81

POINT_MASSES_3D = [
    asb.DynamicsPointMass3DCartesian,
    asb.DynamicsPointMass3DSpeedGammaTrack,
]
CLASSES_3D = [*POINT_MASSES_3D, asb.DynamicsRigidBody3DBodyEuler]


def make_dyn(dynamics_class, speed, gamma=0, track=0, mass=1, **kwargs):
    """Make a dynamics instance of any class that flies in a given direction, with the nose of a body along it."""
    velocity = Rotation.from_euler("ZY", [track, gamma]).apply([speed, 0, 0])
    states = dynamics_class(mass_props=asb.MassProperties(mass=1)).state
    values = dict(zip(["u_e", "v_e", "w_e"], velocity))
    values |= dict(speed=speed, gamma=gamma, track=track)
    values |= dict(u_b=speed, theta=gamma, psi=track)
    return dynamics_class(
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
    is_rigid = dynamics_class is asb.DynamicsRigidBody3DBodyEuler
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
    dyn = dynamics_class(
        asb.MassProperties(mass=1, Ixx=1, Iyy=1, Izz=1), z_e=-500, **states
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

    if dynamics_class is asb.DynamicsRigidBody3DBodyEuler:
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


def test_momentum_of_a_tumbling_body():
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
        dyn = asb.DynamicsRigidBody3DBodyEuler(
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


def test_minimum_time_block_move():
    """Move 1 kg by 1 m, from rest to rest, with at most 1 N: push for 1 s, then brake for 1 s."""
    opti = asb.Opti()
    n = 41
    duration = opti.variable(init_guess=1, lower_bound=0)
    time = np.linspace(0, duration, n)
    dyn = asb.DynamicsPointMass1DHorizontal(
        mass_props=asb.MassProperties(mass=1),
        x_e=opti.variable(init_guess=np.linspace(0, 1, n)),
        u_e=opti.variable(init_guess=1, n_vars=n),
    )
    force = opti.variable(
        init_guess=np.linspace(1, -1, n), lower_bound=-1, upper_bound=1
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
        mass_props=asb.MassProperties(mass=opti.variable(init_guess=m_0, n_vars=n)),
        z_e=opti.variable(init_guess=np.linspace(0, -h, n)),
        w_e=opti.variable(init_guess=-h / duration, n_vars=n),
    )
    thrust = opti.variable(
        init_guess=g * m_0, n_vars=n, lower_bound=0, upper_bound=thrust_max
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
