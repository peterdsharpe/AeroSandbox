import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.numpy._dispatch import jacobian_of
from aerosandbox.propulsion.propeller_slipstream import _elliptic_caps
import pytest


@pytest.fixture(scope="module")
def propeller():
    return asb.Propeller.from_diameter_and_pitch(
        diameter=0.25, pitch=0.13, xyz_c=[0.1, 0.4, -0.05]
    )


def _analyze(propeller, velocity, rpm=6000, **op_point):
    op_point = asb.OperatingPoint(velocity=velocity, **op_point)
    results = asb.BladeElementMomentum(
        propeller=propeller, op_point=op_point, rpm=rpm
    ).run()
    return asb.PropellerSlipstream(propeller, op_point, results), results


def _ring(r, z, a, z_ring):
    """Axial and radial velocity of a vortex ring of radius `a` at `z_ring`, of unit circulation, with complete elliptic integrals."""
    from scipy import special

    dz = z - z_ring
    far, near = (r + a) ** 2 + dz**2, (a - r) ** 2 + dz**2
    K, E = special.ellipk(4 * a * r / far), special.ellipe(4 * a * r / far)
    axial = (K + (a**2 - r**2 - dz**2) / near * E) / (2 * np.pi * far**0.5)
    radial = dz * (-K + (a**2 + r**2 + dz**2) / near * E) / (2 * np.pi * r * far**0.5)
    return axial, radial


def test_elliptic_cap_against_biot_savart():
    """
    The linearized vortex system of an elliptic cap: rings on cylinders of every radius a < 1 from z = 0 downstream, of
    the azimuthal vorticity -du/da of the far wake u = 2 sqrt(1 - a^2), integrated directly. With a = sin(t), the
    vorticity per unit of t is 2 sin(t).
    """
    from scipy import integrate

    def biot_savart(r, z, component):
        def along_z(t):
            def ring(z_ring):
                return _ring(r, z, np.sin(t), z_ring)[component]

            # Beyond z + 20, the rings' field is that of dipoles, which decays as 1 / distance^3
            near = integrate.quad(ring, 0, max(z, 0) + 20, points=[z] if z > 0 else None, epsabs=1e-11, limit=100)
            far = integrate.quad(lambda s: ring(max(z, 0) + 20 / s) * 20 / s**2, 0, 1, epsabs=1e-11)
            return 2 * np.sin(t) * (near[0] + far[0])

        return integrate.quad(along_z, 0, np.pi / 2, points=[np.arcsin(r)] if r < 1 else None, epsabs=1e-10)[0]

    for r, z in [(0.3, 0.2), (0.5, 0.0), (1.4, -0.3), (2.0, 0.0)]:
        axial, radial = _elliptic_caps(np.array(r**2), np.array(z), 1.0)
        assert axial == pytest.approx(biot_savart(r, z, 0), abs=1e-8)
        assert radial * r == pytest.approx(biot_savart(r, z, 1), abs=1e-8)

    # On the axis, the semi-infinite tube of each ring radius gives (1 + z / sqrt(a^2 + z^2)) / 2 per unit vorticity
    for z in (-2.0, -0.3, 0.0, 0.4, 5.0):
        exact = integrate.quad(lambda t: np.sin(t) * (1 + z / (np.sin(t) ** 2 + z**2) ** 0.5), 0, np.pi / 2)[0]
        assert _elliptic_caps(np.array(0.0), np.array(z), 1.0)[0] == pytest.approx(exact, abs=1e-12)


def _cap_field(points, radius=0.7):
    """The velocity of a cap, in Cartesian coordinates, with z downstream."""
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    axial, radial = _elliptic_caps(x**2 + y**2, z, radius)
    return np.stack([radial * x, radial * y, axial], axis=-1)


def test_elliptic_cap_has_no_divergence_and_the_right_vorticity():
    rng = np.random.default_rng(0)
    points = rng.uniform(-1.5, 1.5, size=(40, 3))
    for point in points:
        jacobian = jacobian_of(_cap_field, point)
        assert np.trace(jacobian) == pytest.approx(0, abs=1e-12)
        curl = np.array(
            [jacobian[2, 1] - jacobian[1, 2], jacobian[0, 2] - jacobian[2, 0], jacobian[1, 0] - jacobian[0, 1]]
        )
        # Inside the slipstream, azimuthal vorticity 2 r / (R^2 sqrt(1 - r^2 / R^2)); none outside
        r2 = point[0] ** 2 + point[1] ** 2
        is_inside = (point[2] > 0) & (r2 < 0.49)
        vorticity = np.where(is_inside, 2 / (0.49 * np.sqrt(np.abs(1 - r2 / 0.49))), 0)
        expected = vorticity * np.array([-point[1], point[0], 0])
        assert curl == pytest.approx(expected, abs=1e-10 * (1 + np.abs(vorticity)))


def test_elliptic_cap_is_smooth_across_the_disk_and_on_the_axis():
    """
    The axial velocity has a continuous slope across the disk. The radial one has a kink there, as the vorticity starts at
    the disk: its slope along the axis jumps by the vorticity. Exactly at the disk, the derivatives are the mean.
    """
    for x in (0.0, 0.3, 0.69, 0.71, 1.2):
        below = jacobian_of(_cap_field, np.array([x, 0.0, -1e-9]))
        above = jacobian_of(_cap_field, np.array([x, 0.0, 1e-9]))
        at = jacobian_of(_cap_field, np.array([x, 0.0, 0.0]))
        vorticity = 2 * x / (0.49 * np.sqrt(1 - x**2 / 0.49)) if x < 0.7 else 0
        jump = np.zeros((3, 3))
        jump[0, 2] = vorticity
        assert above - below == pytest.approx(jump, abs=1e-6)
        assert at == pytest.approx((above + below) / 2, abs=1e-6)
    # Values on the axis and at the edge are finite, and the limits beside them
    for z in (-0.5, 0.0, 0.5):
        assert _cap_field(np.array([0.0, 0.0, z])) == pytest.approx(_cap_field(np.array([1e-9, 0.0, z])), abs=1e-8)
        assert np.all(np.isfinite(jacobian_of(_cap_field, np.array([0.0, 0.0, z]))))
    assert np.all(np.isfinite(_cap_field(np.array([0.7, 0.0, 0.0]))))


@pytest.mark.parametrize("velocity", [10.0, 0.0])
def test_thrust_torque_and_limits(propeller, velocity):
    slipstream, results = _analyze(propeller, velocity)
    density = asb.Atmosphere().density()
    r, radius = results["r"], propeller.radius
    center, axis = propeller.xyz_c, np.array([1.0, 0, 0])
    side = np.array([0, np.cos(0.3), np.sin(0.3)])  # Any direction in the disk

    def at(z, radii):
        return slipstream(center + z * axis + np.reshape(radii, (-1, 1)) * side)

    ##### At the disk, the mean axial velocity of each annulus
    mass_flow = 2 * np.pi * r * density * results["velocity"] * np.sind(results["phi_deg"])
    disk_velocity = propeller.n_blades * results["thrust_per_length"] / mass_flow / 2
    assert at(0, r) @ axis == pytest.approx(disk_velocity, rel=1e-12)

    ##### Far downstream, the stream tubes have contracted by one ratio, that of the momentum theory of a uniform disk
    # with the mean velocity at the disk; in hover, to R / sqrt(2)
    far = 1e5 * radius
    line = (np.arange(20000) + 0.5) / 20000 * radius
    mean_disk_velocity = np.sum((at(0, line) @ axis) * 2 * line) * (line[1] - line[0]) / radius**2
    contraction = ((velocity + mean_disk_velocity) / (velocity + 2 * mean_disk_velocity)) ** 0.5
    if velocity == 0:
        assert contraction == pytest.approx(2**-0.5, rel=1e-12)
    profile = at(far, line) @ axis
    edge = line[np.max(np.nonzero(np.abs(profile) > 1e-6 * np.max(profile))[0])]
    assert edge == pytest.approx(contraction * radius, abs=1e-3 * radius)

    far_wake = at(far, contraction * r)
    assert far_wake @ axis == pytest.approx(2 * disk_velocity, rel=1e-6)
    hub = propeller.xsecs[0].radius
    actual = contraction * r
    swirl = np.linalg.norm(far_wake - np.outer(far_wake @ axis, axis), axis=-1)
    angular_momentum = swirl * (actual**4 + hub**4) ** 0.5 / actual
    dr = np.diff(np.linspace(propeller.xsecs[0].radius, radius, len(r) + 1))  # Equal parts, for this blade
    # Thrust and torque are the fluxes of momentum and angular momentum through the annuli
    assert np.sum(mass_flow * (far_wake @ axis) * dr) == pytest.approx(
        np.sum(propeller.n_blades * results["thrust_per_length"] * dr), rel=1e-6
    )
    assert np.sum(mass_flow * angular_momentum * dr) == pytest.approx(
        np.sum(propeller.n_blades * np.abs(results["torque_per_length"]) * dr), rel=1e-5
    )

    ##### Far upstream and far to the side, nothing; upstream, no swirl
    assert np.max(np.abs(at(-1e3 * radius, line))) < 1e-6 * np.max(disk_velocity)
    assert np.max(np.abs(at(0, 1e3 * radius))) < 1e-5 * np.max(disk_velocity)
    upstream = at(-20 * radius, 0.5 * line)
    assert np.max(np.abs(upstream @ np.cross(axis, side))) < 1e-4 * np.max(disk_velocity)


def test_rotation_sense_and_mirror_image(propeller):
    """A symmetric pair turns in opposite senses, and their slipstreams are mirror images."""
    airplane = asb.Airplane(parts=[asb.Group(parts=[propeller], symmetric=True)])
    right, left = airplane.propulsors
    assert (right.rotation, left.rotation) == ("right", "left")

    op_point = asb.OperatingPoint(velocity=10, alpha_deg=4)
    results = asb.BladeElementMomentum(propeller=right, op_point=op_point, rpm=6000).run()
    slipstreams = [asb.PropellerSlipstream(p, op_point, results) for p in (right, left)]
    points = np.random.default_rng(1).uniform([0, -0.6, -0.2], [1, 0.6, 0.2], size=(50, 3))
    flip = np.array([1.0, -1, 1])
    assert slipstreams[1](points * flip) == pytest.approx(slipstreams[0](points) * flip, abs=1e-12)

    # Right: clockwise from behind, so above the axis, the swirl goes to the right (+y), seen from behind
    above = slipstreams[0](np.array(right.xyz_c) + [0.05, 0, 0.08])
    assert above[1] > 0


def test_skew_at_incidence(propeller):
    """
    At an angle of attack, the slipstream's axis goes with the freestream's component in the disk, divided by the axial
    velocity at the disk (Coleman): the field is symmetric about it.
    """
    alpha_deg, velocity = 10.0, 10.0
    slipstream, results = _analyze(propeller, velocity, alpha_deg=alpha_deg)
    center, radius = np.array(propeller.xyz_c), propeller.radius
    up = np.array([0, 0, 1.0])  # The freestream comes from below, so the slipstream rises

    line = (np.arange(20000) + 0.5) / 20000 * radius
    disk = slipstream(center + np.outer(line, [0, 1.0, 0]))[:, 0]
    mean_disk_velocity = np.sum(disk * 2 * line) * (line[1] - line[0]) / radius**2
    z = 0.3
    shift = z * velocity * np.sind(alpha_deg) / (velocity * np.cosd(alpha_deg) + mean_disk_velocity)
    for offset in (0.02, 0.06, 0.1):
        above, below = (
            slipstream(center + [z, 0, 0] + (shift + sign * offset) * up)[0] for sign in (1, -1)
        )
        assert above == pytest.approx(below, rel=1e-4)
        assert above != pytest.approx(slipstream(center + [z, 0, 0] - offset * up)[0], rel=1e-2)


POINTS = np.array(
    [[0.15, 0.43, -0.05], [0.4, 0.33, 0.02], [0.1, 0.4, -0.05], [0.7, 0.52, 0.1], [-0.2, 0.45, 0.0]]
)  # Behind, beside, on the axis, at the edge, ahead of the disk
WEIGHTS = np.array([[1.0, -2, 3], [0.5, 1, -1], [2, 1, 1], [1, 1, -2], [3, 0.2, 1]])


@pytest.mark.parametrize("library", ["torch", "jax"])
def test_values_and_derivatives_in_pytorch_and_jax(propeller, library):
    """By the points and by the propeller's loads, as NumPy's dual numbers give them."""
    slipstream, results = _analyze(propeller, 10.0, alpha_deg=5)
    thrust = results["thrust_per_length"]

    def objective(points, thrust_per_length):
        loaded = asb.PropellerSlipstream(
            propeller, slipstream.op_point, {**results, "thrust_per_length": thrust_per_length}
        )
        return np.sum(np.multiply(loaded(points), WEIGHTS))

    value = objective(POINTS, thrust)
    by_points = jacobian_of(lambda p: objective(p, thrust), POINTS)
    by_thrust = jacobian_of(lambda t: objective(POINTS, t), thrust)

    if library == "torch":
        torch = pytest.importorskip("torch")
        points, loads = (torch.tensor(x, requires_grad=True) for x in (POINTS, thrust))
        computed = torch.as_tensor(objective(np.adopt(points), np.adopt(loads)))
        computed.backward()
        gradients = [points.grad.numpy(), loads.grad.numpy()]
        computed = computed.item()
    else:
        jax = pytest.importorskip("jax")
        with jax.enable_x64(True):
            computed, gradients = jax.jit(jax.value_and_grad(objective, argnums=(0, 1)))(POINTS, thrust)
    assert computed == pytest.approx(value, rel=1e-12)
    assert np.asarray(gradients[0]) == pytest.approx(by_points, rel=1e-10, abs=1e-12)
    assert np.asarray(gradients[1]) == pytest.approx(by_thrust, rel=1e-10, abs=1e-12)


def test_values_and_derivatives_in_opti(propeller):
    """Through `BladeElementMomentum` in an `Opti`, by the rpm, against central differences."""
    op_point = asb.OperatingPoint(velocity=10, alpha_deg=5)

    def objective(rpm, **kwargs):
        results = asb.BladeElementMomentum(propeller=propeller, op_point=op_point, rpm=rpm, **kwargs).run()
        return np.sum(asb.PropellerSlipstream(propeller, op_point, results)(POINTS) * WEIGHTS)

    opti = asb.Opti()
    rpm = opti.variable(init_guess=6000)
    opti.subject_to(rpm == 6000)
    computed = objective(rpm, opti=opti)
    opti.minimize(computed)
    sol = opti.solve(verbose=False, max_runtime=60)
    assert sol(computed) == pytest.approx(objective(6000), rel=1e-6)
    derivative = (objective(6001) - objective(5999)) / 2
    assert -sol(opti.lam_g)[0] == pytest.approx(derivative, rel=1e-4)


@pytest.mark.parametrize(
    "AnalysisClass", [asb.VortexLatticeMethod, asb.LiftingLine, asb.NonlinearLiftingLine]
)
def test_wing_in_slipstreams_and_mirror_images(AnalysisClass):
    """
    A propeller ahead of a wing raises its lift; its mirror image, which turns the other way, gives the mirrored loads, and
    a symmetric pair gives no rolling moment.
    """
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=0.3, airfoil=asb.Airfoil("naca0012")),
            asb.WingXSec(xyz_le=[0.05, 1.0, 0], chord=0.2, airfoil=asb.Airfoil("naca0012")),
        ],
    )
    op_point = asb.OperatingPoint(velocity=12, alpha_deg=4)
    propeller = asb.Propeller.from_diameter_and_pitch(diameter=0.3, pitch=0.2, xyz_c=[-0.15, 0.4, 0])

    def run(parts):
        airplane = asb.Airplane(wings=[wing], parts=parts)
        slipstreams = []
        for placed in airplane.propulsors:
            results = asb.BladeElementMomentum(propeller=placed, op_point=op_point, rpm=5000).run()
            slipstreams.append(asb.PropellerSlipstream(placed, op_point, results))
        return AnalysisClass(
            airplane=airplane,
            op_point=op_point,
            spanwise_resolution=12,
            added_velocity=(lambda p: sum(s(p) for s in slipstreams)) if slipstreams else None,
        ).run()

    without, right = run([]), run([propeller])
    mirrored = asb.Propeller.from_diameter_and_pitch(
        diameter=0.3, pitch=0.2, xyz_c=[-0.15, -0.4, 0], rotation="left"
    )
    left = run([mirrored])
    pair = run([asb.Group(parts=[propeller], symmetric=True)])

    assert right["CL"] > 1.05 * without["CL"]
    assert left["CL"] == pytest.approx(right["CL"], rel=1e-10)
    for key in ("CY", "Cl", "Cn"):
        assert left[key] == pytest.approx(-right[key], rel=1e-8, abs=1e-12)
        assert pair[key] == pytest.approx(0, abs=1e-10)
    assert pair["CL"] - without["CL"] == pytest.approx(2 * (right["CL"] - without["CL"]), rel=0.05)
