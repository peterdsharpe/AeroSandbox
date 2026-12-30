import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision
from aerosandbox.numpy._dispatch import jacobian_of
from aerosandbox.propulsion.propeller_slipstream import _field, _field_of_profiles, _orthonormal, _recurrence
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


CAP = [-1 / 5, -2 / 7, -3 / 35]  # The field of the load (1 - x)^(3/2), x = rho^2 / R^2


def _cap(rho2, z, s, radius):
    return _field(rho2, z, s, radius, CAP, np.maximum(1 - rho2 / radius**2, 0) ** 1.5)


def _profile(x, n, n_terms=8):
    """The axial profile n of `n_terms`, x (1 - x)^(3/2) J_n(x), and the coefficients of its field."""
    J = _orthonormal(np.where(x < 1, x, 1), _recurrence(n_terms, 2))[n]
    return x * np.maximum(1 - x, 0) ** 1.5 * J, list(_field_of_profiles(n_terms)[1][n])


def _exact_cap(rho2, z, radius=1.0, n=None):
    """
    The linearized solution without the disk's depth: s = |z| (and not zero, for z / s). Of the load (1 - x)^(3/2), or of
    the highest profile of 8 terms.
    """
    rho2, z = np.asarray(rho2), np.asarray(z)
    s = np.maximum(np.abs(z), 1e-300)
    if n is None:
        return _cap(rho2, z, s, radius)
    load, coefficients = _profile(rho2 / radius**2, n)
    return _field(rho2, z, s, radius, coefficients, load)


@pytest.mark.parametrize("n", [None, 7])
def test_load_against_biot_savart(n):
    """
    The linearized vortex system of a load L(a): rings on cylinders of every radius a < 1 from z = 0 downstream, of the
    azimuthal vorticity -du/da of the far wake u = 2 L(a), integrated directly. With a = sin(t), the vorticity per unit
    of t is -2 dL/dt: for L = (1 - a^2)^(3/2), 6 sin(t) cos(t)^2; for the highest profile of 8 terms (of order 20 in mu),
    by a complex step.
    """
    from scipy import integrate

    def vorticity(t):
        if n is None:
            return 6 * np.sin(t) * np.cos(t) ** 2
        return -2 * np.imag(_profile(np.sin(t + 1e-30j) ** 2, n)[0]) / 1e-30

    def biot_savart(r, z, component):
        def along_z(t):
            def ring(z_ring):
                return _ring(r, z, np.sin(t), z_ring)[component]

            # Beyond z + 20, the rings' field is that of dipoles, which decays as 1 / distance^3
            near = integrate.quad(ring, 0, max(z, 0) + 20, points=[z] if z > 0 else None, epsabs=1e-10, limit=100)
            far = integrate.quad(lambda s: ring(max(z, 0) + 20 / s) * 20 / s**2, 0, 1, epsabs=1e-10)
            return vorticity(t) * (near[0] + far[0])

        return integrate.quad(along_z, 0, np.pi / 2, points=[np.arcsin(r)] if r < 1 else None, epsabs=1e-9)[0]

    for r, z in [(0.3, 0.2), (0.5, 0.0), (1.4, -0.3), (0.99, 0.01)]:
        axial, radial = _exact_cap(r**2, z, n=n)
        assert axial == pytest.approx(biot_savart(r, z, 0), abs=1e-8)
        assert radial * r == pytest.approx(biot_savart(r, z, 1), abs=1e-8)


def _cap_field(points, radius=0.7, depth=None):
    """The velocity of a load, in Cartesian coordinates, with z downstream: exact, or with the disk's depth."""
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    s = np.abs(z) if depth is None else np.softmax(z, -z, softness=depth)
    axial, radial = _cap(x**2 + y**2, z, s, radius)
    return np.stack([radial * x, radial * y, axial], axis=-1)


def _curl(jacobian):
    return np.array(
        [jacobian[2, 1] - jacobian[1, 2], jacobian[0, 2] - jacobian[2, 0], jacobian[1, 0] - jacobian[0, 1]]
    )


def test_load_has_no_divergence_and_the_right_vorticity():
    """Exact: the vorticity of the wake, -du/dr = 6 r sqrt(1 - r^2 / R^2) / R^2 behind the disk; none elsewhere."""
    for point in np.random.default_rng(0).uniform(-1.5, 1.5, size=(40, 3)):
        jacobian = jacobian_of(_cap_field, point)
        assert np.trace(jacobian) == pytest.approx(0, abs=1e-12)
        r2 = point[0] ** 2 + point[1] ** 2
        vorticity = 6 * np.sqrt(np.maximum(1 - r2 / 0.49, 0)) / 0.49 if point[2] > 0 else 0
        assert _curl(jacobian) == pytest.approx(vorticity * np.array([-point[1], point[0], 0]), abs=1e-10)


def test_depth_of_the_disk():
    """
    With the disk's depth h, the field is smooth across the disk's plane, inside and outside of its edge, and at the
    edge itself; its divergence and its difference from the exact field fall as exp(-2 |z| / h).
    """
    depth = 0.02
    for x in (0.0, 0.3, 0.7, 0.9):
        below, at, above = (jacobian_of(lambda p: _cap_field(p, depth=depth), np.array([x, 0, z])) for z in (-1e-9, 0, 1e-9))
        assert np.all(np.isfinite(at))
        assert above == pytest.approx(below, abs=1e-6)
        assert at == pytest.approx(below, abs=1e-6)
    for distance in (5, 10):
        for x in (0.2, 0.69, 0.71, 1.2):
            for z in (-distance * depth, distance * depth):
                point = np.array([x, 0, z])
                error = np.exp(-2 * distance) * 40
                assert np.trace(jacobian_of(lambda p: _cap_field(p, depth=depth), point)) == pytest.approx(0, abs=error / depth)
                assert _cap_field(point, depth=depth) == pytest.approx(_cap_field(point), abs=error)


@pytest.mark.parametrize("velocity", [10.0, 0.0])
def test_thrust_torque_and_limits(propeller, velocity):
    slipstream, results = _analyze(propeller, velocity)
    density = asb.Atmosphere().density()
    r, radius = results["r"], propeller.radius
    center, axis = propeller.xyz_c, np.array([1.0, 0, 0])
    side = np.array([0, np.cos(0.3), np.sin(0.3)])  # Any direction in the disk

    def at(z, radii):
        return slipstream(center + z * axis + np.reshape(radii, (-1, 1)) * side)

    ##### At the disk, half the far wake's axial velocity, and half its swirl. The thrust and the torque are the fluxes
    # of momentum and angular momentum through the annuli, as in `BladeElementMomentum`.
    mass_flow = 2 * np.pi * r * density * results["velocity"] * np.sind(results["phi_deg"])
    widths = _widths(propeller, results)
    disk = at(0, r)
    around = np.cross(-axis, side)  # The sense of rotation, at the points
    swirl = disk @ around
    blades = propeller.n_blades
    assert np.sum(mass_flow * 2 * (disk @ axis) * widths) == pytest.approx(
        blades * np.sum(results["thrust_per_length"] * widths), rel=1e-10
    )
    assert np.sum(mass_flow * 2 * swirl * r * widths) == pytest.approx(
        blades * np.sum(results["torque_per_length"] * widths), rel=1e-10
    )
    # Close to the annuli's own values, but for the outer few percent of the radius, where Prandtl's tip loss is not C^1
    own = blades * results["thrust_per_length"] / mass_flow / 2
    inner = r < 0.85 * radius
    assert np.max(np.abs(disk @ axis - own)[inner]) < 0.1 * np.max(own)

    ##### On the axis, at the disk and far downstream, no velocity, as the hub sheds no vorticity
    assert np.max(np.abs(at(np.array([[0], [1e3 * radius]]), 0))) == pytest.approx(0, abs=1e-4 * np.max(own))

    ##### Far downstream, the stream tubes have contracted by one ratio, that of the momentum theory of a uniform disk
    # with the mean velocity at the disk; in hover, to R / sqrt(2)
    line = (np.arange(20000) + 0.5) / 20000 * radius
    mean_disk_velocity = np.sum((at(0, line) @ axis) * 2 * line) * (line[1] - line[0]) / radius**2
    contraction = ((velocity + mean_disk_velocity) / (velocity + 2 * mean_disk_velocity)) ** 0.5
    if velocity == 0:
        assert contraction == pytest.approx(2**-0.5, rel=1e-12)
    far = at(1e3 * radius, contraction * r)  # Where the far wake is reached to about (R / z)^2
    assert far @ axis == pytest.approx(2 * (disk @ axis), rel=1e-4, abs=1e-4 * np.max(own))
    far_swirl = far @ around
    assert far_swirl * contraction == pytest.approx(2 * swirl, rel=1e-4, abs=1e-4 * np.max(swirl))
    assert np.max(np.abs(at(1e3 * radius, 1.0001 * contraction * radius))) < 1e-4 * np.max(own)

    ##### Far upstream and far to the side, nothing; upstream, no swirl
    assert np.max(np.abs(at(-1e3 * radius, line))) < 1e-4 * np.max(own)  # As (R / z)^2
    assert np.max(np.abs(at(0, 1e3 * radius))) < 1e-5 * np.max(own)
    upstream = at(-20 * radius, 0.5 * line)
    assert np.max(np.abs(upstream @ np.cross(axis, side))) < 1e-6 * np.max(own)


def _widths(propeller, results):
    """The widths of the annuli: each section of the blade has as many stations, in equal parts."""
    sections = np.diff([xsec.radius for xsec in propeller.xsecs])
    return np.repeat(sections, len(results["r"]) // len(sections)) / (len(results["r"]) // len(sections))


def test_field_is_smooth(propeller):
    """
    No kink, where one could hide: across the disk's plane (inside, outside, and at the edge), across the slipstream's
    edge downstream, at the hub's radius, and on the axis, also at an angle of attack (Coleman's skew).
    """
    slipstream, results = _analyze(propeller, 10.0, alpha_deg=8)
    center, radius = np.array(propeller.xyz_c), propeller.radius
    hub = propeller.xsecs[0].radius
    points = [(z, y) for z in (0.0, 1e-3) for y in (0.0, hub, 0.5 * radius, radius, 1.2 * radius)]
    for z, y in points:
        # At an angle of attack, the slipstream's axis rises; the edges are found along y, which stays square to it
        point = center + [z, 0, 0] + [0, y, 0]
        jacobians = [jacobian_of(slipstream, point + step) for step in (-1e-12 * np.eye(3)[[0, 1]], 1e-12 * np.eye(3)[[0, 1]])]
        assert np.all(np.isfinite(jacobians[0]))
        # A kink would differ by about the slope itself; at the edge, the profiles' curvature is infinite (C^1, not C^2),
        # which gives about sqrt(1e-12 / R) of it
        assert jacobians[0] == pytest.approx(jacobians[1], abs=1e-3 * np.max(np.abs(jacobians[0]))), (z, y)


@pytest.mark.parametrize("n_terms", [8, 48])
def test_legendre_functions_blend_smoothly(n_terms):
    """
    The q_n come from the recurrence upwards for small lambda and from Miller's method for larger, blended by a
    C^infinity step in between; on the axis, lambda = |z| / R. At the blend's ends and middle, and at the old switch,
    the field and its slope have no step: their differences across +-d shrink in proportion to d, to rounding.
    """
    order = 2 * n_terms + 4
    upper = np.log(1e-12 / np.finfo(float).eps) / (2 * order + 1)
    n = n_terms - 1

    def field(point):
        x, y, z = point[..., 0], point[..., 1], point[..., 2]
        load, coefficients = _profile(x**2 + y**2, n, n_terms)
        axial, radial = _field(x**2 + y**2, z, np.abs(z), 1.0, coefficients, load)
        return np.stack([radial * x, radial * y, axial], axis=-1)

    # The blend's lower end and middle, where the field near the disk loses a few digits to rounding, its upper end, and
    # the old switch, where a step of 1e-14 of the slope would fail
    for k, rounding in [(0.5, 1e-9), (0.75, 1e-10), (1, 1e-12), (10 / np.log(1e-12 / np.finfo(float).eps), 1e-12)]:
        lam = np.sinh(k * upper)
        for side in (1, -1):
            for f in (field, lambda p: jacobian_of(field, p)):
                scale = np.max(np.abs(f(np.array([0.0, 0, side * lam]))))
                wide, narrow = (
                    f(np.array([0.0, 0, side * lam * (1 + d)])) - f(np.array([0.0, 0, side * lam * (1 - d)]))
                    for d in (1e-9, 1e-11)
                )
                assert 100 * narrow == pytest.approx(wide, abs=rounding * scale), (k, side)


def test_profiles_converge(propeller):
    """
    The profiles are projections on functions of which those of fewer terms are among those of more, so their error
    can only fall with more terms, in the norm of the projection: the kinetic energy of the far wake, of u^2 and of
    (K / r)^2 over the disk's area. It falls to a few percent of the profiles' own.
    """
    slipstream, results = _analyze(propeller, 10.0)
    density = asb.Atmosphere().density()
    radius, hub = propeller.radius, propeller.xsecs[0].radius
    mass_flow = 2 * np.pi * results["r"] * density * results["velocity"] * np.sind(results["phi_deg"])
    nodes = np.concatenate([[0, (hub / radius) ** 2], (results["r"] / radius) ** 2, [1]])
    targets = [  # The annuli's values at the disk, interpolated linearly in x, from zero at the hub and the tip
        np.interp(x := (np.arange(20000) + 0.5) / 20000, nodes, np.concatenate([[0, 0], values, [0]]))
        for values in (
            propeller.n_blades * results["thrust_per_length"] / mass_flow / 2,
            propeller.n_blades * results["torque_per_length"] / mass_flow,
        )
    ]
    side = np.array([0, np.cos(0.3), np.sin(0.3)])
    around = np.cross([-1.0, 0, 0], side)
    errors = []
    for n_terms in (2, 4, 8, 16, 32, 48):
        disk = asb.PropellerSlipstream(propeller, slipstream.op_point, results, n_terms=n_terms)(
            np.array(propeller.xyz_c) + np.outer(x**0.5 * radius, side)
        )
        u, K = disk[:, 0], 2 * x**0.5 * radius * (disk @ around)  # At the disk, half the swirl
        errors.append([np.mean((u - targets[0]) ** 2), np.mean((K - targets[1]) ** 2 / x)])
    errors = np.array(errors) ** 0.5
    assert np.all(np.diff(errors, axis=0) <= 1e-9 * errors[0])
    scales = [np.mean(targets[0] ** 2) ** 0.5, np.mean(targets[1] ** 2 / x) ** 0.5]
    assert np.all(errors[-1] < 0.03 * np.array(scales))


def test_loads_converge():
    """
    The lift that a propeller adds to a wing behind it, near static thrust, and the rolling moment of its swirl: with the
    default number of terms, within 1% of those with 120 (where they converge slowest, as the study shows).
    """
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=0.3, airfoil=asb.Airfoil("naca0012")),
            asb.WingXSec(xyz_le=[0.05, 1.0, 0], chord=0.2, airfoil=asb.Airfoil("naca0012")),
        ],
    )
    airplane = asb.Airplane(wings=[wing])
    op_point = asb.OperatingPoint(velocity=4, alpha_deg=4)
    propeller = asb.Propeller.from_diameter_and_pitch(diameter=0.3, pitch=0.2, xyz_c=[-0.15, 0.4, 0])
    results = asb.BladeElementMomentum(propeller=propeller, op_point=op_point, rpm=6000, radial_resolution=4).run()

    def loads(**kwargs):
        slipstream = asb.PropellerSlipstream(propeller, op_point, results, **kwargs)
        aero = asb.VortexLatticeMethod(airplane, op_point, spanwise_resolution=24, added_velocity=slipstream).run()
        return np.array([aero["CL"], aero["Cl"]])

    without = asb.VortexLatticeMethod(airplane, op_point, spanwise_resolution=24).run()["CL"]
    default, more = loads(), loads(n_terms=120)
    default[0], more[0] = default[0] - without, more[0] - without
    assert default == pytest.approx(more, rel=0.01)


def test_results_of_another_propeller_fail(propeller):
    _, results = _analyze(propeller, 10.0)
    other = asb.Propeller.from_diameter_and_pitch(diameter=0.3, pitch=0.13)  # As many stations, at other radii
    with pytest.raises(ValueError, match="do not fit"):
        asb.PropellerSlipstream(other, asb.OperatingPoint(velocity=10), results)(np.zeros((1, 3)))


def test_kept_terms_follow_every_input(propeller):
    """
    With numbers, what doesn't depend on the points is kept for the next calls, by the values of all that it depends on:
    a change of the results, the propeller, its sense of rotation, the operating point or the number of terms, also in
    the object after a call, gives the field that a new slipstream gives without anything kept.
    """
    from aerosandbox.propulsion import propeller_slipstream

    slipstream, results = _analyze(propeller, 10.0, alpha_deg=3)
    points = np.array([[0.2, 0.42, -0.04], [0.5, 0.35, 0.0]])
    changes = {
        "results": {**results, "thrust_per_length": 1.1 * results["thrust_per_length"]},
        "propeller": asb.Propeller.from_diameter_and_pitch(
            diameter=0.25, pitch=0.13, xyz_c=[0.1, 0.4, -0.05], xyz_normal=[1, 0.1, 0]
        ),
        "rotation": asb.Propeller.from_diameter_and_pitch(
            diameter=0.25, pitch=0.13, xyz_c=[0.1, 0.4, -0.05], rotation="left"
        ),
        "op_point": asb.OperatingPoint(velocity=10.0, alpha_deg=6),
        "n_terms": 24,
    }
    for name, value in changes.items():
        edited = asb.PropellerSlipstream(propeller, slipstream.op_point, results)
        before = edited(points)
        setattr(edited, "propeller" if name == "rotation" else name, value)
        after = edited(points)
        propeller_slipstream._TERMS.clear()
        expected = asb.PropellerSlipstream(edited.propeller, edited.op_point, edited.results, n_terms=edited.n_terms)(points)
        assert np.max(np.abs(after - before)) > 1e-3 * np.max(np.abs(before)), name
        assert np.array_equal(after, expected), name


def test_rotation_sense_and_mirror_image(propeller):
    """A symmetric pair turns in opposite senses, and their slipstreams are mirror images."""
    airplane = asb.Airplane(parts=[asb.Group(parts=[propeller], symmetric=True)])
    right, left = airplane.propulsors
    assert isinstance(right, asb.Propeller) and isinstance(left, asb.Propeller)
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


N_TERMS = 12  # Of the libraries' tests, which check the arithmetic: fewer than the default, as JAX compiles each step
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
            propeller, slipstream.op_point, {**results, "thrust_per_length": thrust_per_length}, n_terms=N_TERMS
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
        gradients = [np.asarray(x.grad) for x in (points, loads)]
        computed = computed.item()
    else:
        jax = pytest.importorskip("jax")
        with jax_in_double_precision():
            computed, gradients = jax.jit(jax.value_and_grad(objective, argnums=(0, 1)))(POINTS, thrust)
    assert computed == pytest.approx(value, rel=1e-9)
    assert np.asarray(gradients[0]) == pytest.approx(by_points, rel=1e-8, abs=1e-10)
    assert np.asarray(gradients[1]) == pytest.approx(by_thrust, rel=1e-8, abs=1e-10)

    # Also by the loads in the object, as a tree of the library: the field follows its attributes
    numbers = {k: np.asarray(v, dtype=float) if np.asarray(v).dtype.kind in "fi" else v for k, v in results.items()}
    slipstream = asb.PropellerSlipstream(propeller, slipstream.op_point, numbers, n_terms=N_TERMS)
    if library == "torch":
        from torch.utils import _pytree

        tree = _pytree.tree_map(lambda x: torch.as_tensor(x, dtype=torch.float64), slipstream)
        by_tree = torch.func.grad(lambda s: torch.as_tensor(np.sum(np.multiply(s(POINTS), WEIGHTS))))(tree)
    else:
        with jax_in_double_precision():
            by_tree = jax.grad(lambda s: jax.numpy.asarray(np.sum(np.multiply(s(POINTS), WEIGHTS))))(slipstream)
    assert np.asarray(by_tree.results["thrust_per_length"]) == pytest.approx(by_thrust, rel=1e-8, abs=1e-10)


def test_jax_compiles_each_recurrence_once():
    """
    JAX traces one step of each of the slipstream's recurrences and sums (see `np._dispatch.scan()`), so the gradient's
    program, and its compile time, hardly grow with the number of terms (5.5 times from 4 to 48 terms when they were
    unrolled, then compiling in 100 s).
    """
    jax = pytest.importorskip("jax")
    op_point = asb.OperatingPoint(velocity=10, alpha_deg=5)
    propeller = asb.Propeller.from_diameter_and_pitch(diameter=0.25, pitch=0.13, xyz_c=[0.1, 0.4, -0.05])
    results = asb.BladeElementMomentum(propeller=propeller, op_point=op_point, rpm=6000).run()

    def size(n_terms):
        slipstream = asb.PropellerSlipstream(propeller, op_point, results, n_terms=n_terms)
        program = jax.make_jaxpr(jax.grad(lambda p: jax.numpy.sum(slipstream(p))))(POINTS[:1])
        return len(str(program).splitlines())

    with jax_in_double_precision():
        assert size(48) < 1.5 * size(4)


def test_values_and_derivatives_in_opti(propeller):
    """Through `BladeElementMomentum` in an `Opti`, by the rpm, against central differences."""
    op_point = asb.OperatingPoint(velocity=10, alpha_deg=5)

    def objective(rpm, **kwargs):
        results = asb.BladeElementMomentum(propeller=propeller, op_point=op_point, rpm=rpm, **kwargs).run()
        return np.sum(asb.PropellerSlipstream(propeller, op_point, results, n_terms=N_TERMS)(POINTS) * WEIGHTS)

    opti = asb.Opti()
    rpm = opti.variable(init_guess=6000)
    opti.subject_to(rpm == 6000)
    computed = objective(rpm, opti=opti)
    opti.minimize(computed)
    sol = opti.solve(verbose=False, max_runtime=60)
    assert sol(computed) == pytest.approx(objective(6000), rel=1e-6)
    derivative = (objective(6001) - objective(5999)) / 2
    assert -sol(opti.lam_g)[0] == pytest.approx(derivative, rel=1e-4)


@pytest.mark.parametrize("as_many", ["points as x, y, z", "Gauss nodes as parts"])
def test_as_many_as_a_fixed_vector_in_opti(propeller, as_many):
    """
    In an `Opti`, at 3 points, and with as many Gauss nodes (n_terms + 4) as parts between the hub, the stations and the
    tip, the velocities are those of numbers: a column of the points' distances and a vector of x, y, z, or one of the
    parts and a vector of the nodes, would be an ambiguous pair, which arrays of an optimization refuse.
    """
    op_point = asb.OperatingPoint(velocity=10.0, alpha_deg=5)
    results = asb.BladeElementMomentum(propeller=propeller, op_point=op_point, rpm=6000).run()
    n_points, n_terms = (3, N_TERMS) if as_many == "points as x, y, z" else (2, np.size(results["chord"]) + 1 - 4)
    points = np.linspace(0.2, 1, n_points)[:, None] * np.array([1.0, 0.3, 0.1])
    slipstream = asb.PropellerSlipstream(propeller, op_point, results, n_terms=n_terms)
    opti = asb.Opti()  # The diameter an unknown, so that the stations are, too
    in_opti = asb.Propeller.from_diameter_and_pitch(diameter=opti.parameter(0.25), pitch=0.13, xyz_c=[0.1, 0.4, -0.05])
    results = asb.BladeElementMomentum(propeller=in_opti, op_point=op_point, rpm=6000, opti=opti).run()
    velocities = asb.PropellerSlipstream(in_opti, op_point, results, n_terms=n_terms)(points)
    assert np.shape(velocities) == (n_points, 3)
    sol = opti.solve(verbose=False, max_runtime=60)
    assert sol(velocities) == pytest.approx(slipstream(points), rel=1e-6, abs=1e-9)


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

    calls = []

    def run(parts):
        airplane = asb.Airplane(wings=[wing], parts=parts)
        slipstreams = []
        for placed in airplane.propulsors:
            assert isinstance(placed, asb.Propeller)
            results = asb.BladeElementMomentum(propeller=placed, op_point=op_point, rpm=5000).run()
            slipstreams.append(asb.PropellerSlipstream(placed, op_point, results))

        def field(points):
            calls.append(np.array(points))
            return sum(s(points) for s in slipstreams)

        return AnalysisClass(
            airplane=airplane,
            op_point=op_point,
            spanwise_resolution=12,
            added_velocity=field if slipstreams else None,
        ).run()

    without, right = run([]), run([propeller])
    if AnalysisClass is not asb.NonlinearLiftingLine:  # Whose first guess is a LiftingLine, which takes it again
        # The field once at each set of points
        assert not any(np.array_equal(a, b) for i, a in enumerate(calls) for b in calls[:i])
    mirrored = asb.Propeller.from_diameter_and_pitch(
        diameter=0.3, pitch=0.2, xyz_c=[-0.15, -0.4, 0], rotation="left"
    )
    left = run([mirrored])
    pair = run([asb.Group(parts=[propeller], symmetric=True)])

    assert right["CL"] > 1.04 * without["CL"]
    assert left["CL"] == pytest.approx(right["CL"], rel=1e-10)
    for key in ("CY", "Cl", "Cn"):
        assert left[key] == pytest.approx(-right[key], rel=1e-8, abs=1e-12)
        assert pair[key] == pytest.approx(0, abs=1e-10)
    assert pair["CL"] - without["CL"] == pytest.approx(2 * (right["CL"] - without["CL"]), rel=0.05)
