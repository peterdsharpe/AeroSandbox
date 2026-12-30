import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision
from aerosandbox.structures import CantileverBeam

L = 6.0  # [m]
EI = 2e4  # [N m^2]
GJ = 1e4  # [N m^2]


def test_uniform_load():
    """
    Compare with the closed form for a uniform load q: u_tip = q L^4 / (8 EI), M_root = q L^2 / 2,
    and u(y) = q y^2 (6 L^2 - 4 L y + y^2) / (24 EI). (Hibbeler, "Mechanics of Materials", Appendix C.)
    """
    q = 100.0
    y = np.linspace(0, L, 21)
    beam = CantileverBeam(y=y, EI=EI, force_per_length=q)

    assert beam.shear == pytest.approx(q * (L - y))
    assert beam.bending_moment == pytest.approx(q * (L - y) ** 2 / 2)
    exact = q * y**2 * (6 * L**2 - 4 * L * y + y**2) / (24 * EI)
    assert beam.heave == pytest.approx(exact, abs=2e-3 * exact[-1])
    assert beam.slope[-1] == pytest.approx(q * L**3 / (6 * EI), rel=2e-3)
    assert np.all(beam.twist_deg == 0)


def test_triangular_load_and_chordwise_bending():
    """
    Compare with the closed form for a load that falls from q at the root to zero at the tip:
    u_tip = q L^4 / (30 EI), M_root = q L^2 / 6.
    """
    q = 100.0
    y = np.linspace(0, L, 21)
    load = q * (1 - y / L)
    beam = CantileverBeam(
        y=y,
        EI=EI,
        EI_chordwise=3 * EI,
        force_per_length=load,
        chordwise_force_per_length=load,
    )
    assert beam.bending_moment[0] == pytest.approx(q * L**2 / 6)
    assert beam.heave[-1] == pytest.approx(q * L**4 / (30 * EI), rel=3e-3)
    assert beam.chordwise_bending_moment[0] == pytest.approx(q * L**2 / 6)
    assert beam.chordwise_deflection == pytest.approx(beam.heave / 3)


def test_tapered_beam_with_tip_force():
    """
    A beam whose EI falls linearly to a quarter at the tip, EI(y) = EI (1 - k y / L), k = 0.75, with a
    force P at the tip. Integrating (L - y)^2 / EI(y) (unit-load method) gives, with r = 1 - k:

        u_tip = P L^3 / (EI k^3) * ((1 - r^2) / 2 - 2 r (1 - r) - r^2 ln(r))
    """
    P, k = 80.0, 0.75
    r = 1 - k
    y = np.linspace(0, L, 41)
    beam = CantileverBeam(y=y, EI=EI * (1 - k * y / L), point_forces={L: P})
    exact = (
        P * L**3 / (EI * k**3) * ((1 - r**2) / 2 - 2 * r * (1 - r) - r**2 * np.log(r))
    )
    assert beam.heave[-1] == pytest.approx(exact, rel=2e-3)


def test_point_loads():
    """
    Compare with the closed form for a force P at a: u_tip = P a^2 (3 L - a) / (6 EI). Also with the
    force between two stations.
    """
    P = 50.0
    y = np.linspace(0, L, 31)
    for a in [y[10], y[10] + 0.07]:
        beam = CantileverBeam(y=y, EI=EI, point_forces={a: P})
        assert beam.bending_moment[0] == pytest.approx(P * a)
        assert beam.shear[0] == pytest.approx(P)
        assert beam.shear[-1] == 0
        assert beam.heave[-1] == pytest.approx(
            P * a**2 * (3 * L - a) / (6 * EI), rel=2e-3
        )

    # At the root, a load only loads the clamp
    beam = CantileverBeam(y=y, EI=EI, point_forces={0: P})
    assert beam.shear == pytest.approx(P * (y == 0))
    assert np.all(beam.heave == 0)

    for a in (-1, L + 1):
        with pytest.raises(ValueError, match="not on the beam"):
            CantileverBeam(y=y, EI=EI, point_forces={a: P})


def test_torsion():
    """
    Compare with the closed forms for a uniform torque t, twist_tip = t L^2 / (2 GJ), and for a point
    torque T at a, twist_tip = T a / GJ.
    """
    y = np.linspace(0, L, 21)
    beam = CantileverBeam(y=y, EI=EI, GJ=GJ, torque_per_length=30.0)
    assert np.radians(beam.twist_deg[-1]) == pytest.approx(30 * L**2 / (2 * GJ))

    for a in [y[10], y[10] + 0.07]:
        beam = CantileverBeam(y=y, EI=EI, GJ=GJ, point_torques={a: 100.0})
        assert np.radians(beam.twist_deg) == pytest.approx(100 * np.minimum(y, a) / GJ)
        assert beam.torque[0] == pytest.approx(100)


def test_inertia_relief():
    """
    Masses that weigh as much as the lift, distributed in the same way, leave no load on the beam.
    """
    y = np.linspace(0, L, 21)
    beam = CantileverBeam(
        y=y,
        EI=EI,
        force_per_length=3 * 9.81 * 2.0,
        point_forces={2.5: 3 * 9.81 * 4.0},
        mass_per_length=2.0,
        point_masses={2.5: 4.0},
        load_factor=3,
    )
    assert beam.bending_moment == pytest.approx(0, abs=1e-9)
    assert beam.heave == pytest.approx(0, abs=1e-9)


def test_bad_input():
    for y in ([0, 1, 1], [2, 1, 0], [0]):
        with pytest.raises(ValueError, match="must increase"):
            CantileverBeam(y=y, EI=EI)
    with pytest.raises(ValueError, match="`force_per_length` must be a single value"):
        CantileverBeam(y=np.linspace(0, L, 5), EI=EI, force_per_length=np.ones(4))


def test_agrees_with_tube_spar_bending_structure():
    """Compare with `TubeSparBendingStructure`, which solves the same equations with `Opti`."""
    from aerosandbox.structures.tube_spar_bending import TubeSparBendingStructure

    old = TubeSparBendingStructure(
        length=L,
        diameter_function=lambda y: 0.1 - 0.01 * y,
        wall_thickness_function=1e-3,
        bending_distributed_force_function=lambda y: 100 * (1 - y / L),
        points_per_point_load=60,
    )
    new = CantileverBeam(
        y=old.y,
        EI=old.elastic_modulus * old.I,
        force_per_length=old.distributed_force,
    )
    assert new.heave[-1] == pytest.approx(old.u[-1], rel=2e-3)


def test_in_optimization():
    """
    Everything can be a CasADi variable. The gradient of the tip deflection agrees with finite
    differences, and a strut (an unknown force that holds its attachment in place) can be solved for.
    """
    import casadi as cas

    def tip_deflection(x):
        y = np.linspace(0, x[0], 15)
        beam = CantileverBeam(
            y=y,
            EI=x[1] * 1e4 * (1 - 0.5 * y / x[0]),
            GJ=x[1] * 1e4,
            force_per_length=x[2] * 100 * (1 - (y / x[0]) ** 2),
            torque_per_length=10 * y,
            point_torques={x[3]: 20.0},
            point_masses={x[3]: 3.0},
            mass_per_length=x[2],
            load_factor=x[4],
        )
        return beam.heave[-1] + beam.twist_deg[-1]

    x0 = np.array([6.0, 2.0, 1.5, 2.9, 3.0])
    x = cas.MX.sym("x", 5)
    f = cas.Function("f", [x], [tip_deflection(x), cas.gradient(tip_deflection(x), x)])
    value, gradient = f(x0)
    assert float(value) == pytest.approx(tip_deflection(x0))
    for i in range(5):
        dx = 1e-5 * np.eye(5)[i]
        assert float(gradient[i]) == pytest.approx(
            (tip_deflection(x0 + dx) - tip_deflection(x0 - dx)) / 2e-5, rel=1e-4
        )

    # A propped cantilever carries 3/8 of a uniform load at the prop at its tip
    opti = asb.Opti()
    strut_force = opti.variable(init_guess=0, scale=100)
    beam = CantileverBeam(
        y=np.linspace(0, L, 41),
        EI=EI,
        force_per_length=100,
        point_forces={L: strut_force},
    )
    opti.subject_to(beam.heave[-1] == 0)
    sol = opti.solve(verbose=False)
    assert sol(strut_force) == pytest.approx(-3 / 8 * 100 * L, rel=2e-3)


def test_a_batch_of_load_cases():
    """
    Loads in proportion to the dynamic pressures of 3 operating points, of the shape (3, len(y)), with a load factor and
    point loads for each, give a batch of beams: the same as a loop over the cases, with numbers, in an optimization,
    and with PyTorch and JAX, whose gradients agree with differences (the beam is linear in its loads).
    """
    y = np.linspace(0, L, 11)
    q = np.array([100.0, 300.0, 600.0])  # Dynamic pressures [Pa]
    load_factor = np.array([1.0, 2.0, 3.5])
    tip_force = np.array([5.0, 0.0, -5.0])

    def per_case(x):
        return np.reshape(x, np.shape(x) + (1,))

    def make(q, load_factor=1.0, tip_force=0.0):
        return CantileverBeam(
            y=y,
            EI=EI * (1 - 0.5 * y / L),
            GJ=GJ,
            EI_chordwise=3 * EI,
            force_per_length=0.4 * per_case(q) * (1 - (y / L) ** 2),
            torque_per_length=-0.02 * per_case(q) * np.ones(11),
            chordwise_force_per_length=0.01 * per_case(q),
            point_forces={L: tip_force},
            point_torques={L / 2: tip_force},
            mass_per_length=1.5,
            point_masses={2.0: 3.0},
            load_factor=load_factor,
        )

    names = [
        "shear",
        "bending_moment",
        "chordwise_shear",
        "chordwise_bending_moment",
        "torque",
        "heave",
        "slope",
        "chordwise_deflection",
        "twist_deg",
    ]
    batch = make(q, load_factor, tip_force)
    for i in range(3):
        one = make(q[i], load_factor[i], tip_force[i])
        for name in names:
            assert np.shape(getattr(batch, name)) == (3, 11), name
            assert getattr(batch, name)[i] == pytest.approx(
                getattr(one, name), rel=1e-13, abs=1e-13
            ), name

    # A propped cantilever for each case carries 3/8 of its uniform load at the prop at its tip
    opti = asb.Opti()
    strut_force = opti.variable(init_guess=np.zeros(3), scale=100)
    beam = CantileverBeam(
        y=np.linspace(0, L, 41),
        EI=EI,
        force_per_length=per_case(q) * 0.4,
        point_forces={L: strut_force},
    )
    opti.subject_to(beam.heave[:, -1] == 0)
    sol = opti.solve(verbose=False)
    assert sol(strut_force) == pytest.approx(-3 / 8 * 0.4 * q * L, rel=2e-3)

    differences = make(q + 1).heave[:, -1] - make(q).heave[:, -1]
    torch = pytest.importorskip("torch")
    pressures = torch.tensor(q, requires_grad=True)
    (gradient,) = torch.autograd.grad(make(pressures).heave[:, -1].sum(), pressures)
    assert gradient.numpy() == pytest.approx(differences, rel=1e-9)

    jax = pytest.importorskip("jax")
    with jax_in_double_precision():
        jax_gradient = jax.grad(lambda q: jax.numpy.sum(make(q).heave[:, -1]))(
            jax.numpy.asarray(q)
        )
    assert [float(g) for g in jax_gradient] == pytest.approx(differences, rel=1e-9)


# `torch.tensor(100.0) * np.ones((1, 5))` warns in NumPy 2, through PyTorch's `Tensor.__array_wrap__()`, not AeroSandbox
@pytest.mark.filterwarnings("ignore:__array_wrap__ must accept context:DeprecationWarning")
def test_a_batch_of_one_keeps_its_axis():
    """In every library, and in an optimization, a batch of one keeps its axis."""
    y = np.linspace(0, L, 5)

    def get_shape(q):
        beam = CantileverBeam(y=y, EI=EI, force_per_length=q * np.ones((1, 5)))
        return tuple(np.shape(beam.heave))

    assert get_shape(100.0) == (1, 5)
    assert get_shape(asb.Opti().variable(init_guess=100.0)) == (1, 5)
    torch = pytest.importorskip("torch")
    assert get_shape(torch.tensor(100.0)) == (1, 5)
    jax = pytest.importorskip("jax")
    assert get_shape(jax.numpy.asarray(100.0)) == (1, 5)
