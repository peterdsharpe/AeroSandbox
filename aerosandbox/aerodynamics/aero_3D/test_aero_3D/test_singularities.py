"""Tests the velocities that horseshoe vortices and point sources induce: the base of all vortex methods here."""

import math

import casadi as cas
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D.singularities.point_source import (
    calculate_induced_velocity_point_source,
)
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    _get_solid_core_factor,
    calculate_induced_velocity_horseshoe,
)


def smooth_step(q):
    """The factor of a solid core within it, S(q) = 1 / (1 + exp(1 / q - 1 / (1 - q))), for 0 < q < 1."""
    return 1 / (1 + np.exp(1 / q - 1 / (1 - q)))


def get_horseshoe_velocity(point, left, right, **kwargs) -> np.ndarray:
    return np.array(
        calculate_induced_velocity_horseshoe(*point, *left, *right, **kwargs)
    )


def evaluate(components) -> np.ndarray:
    """Get the numbers of the components of a CasADi vector."""
    return cas.evalf(cas.vertcat(*components)).full().flatten()


def integrate_biot_savart(point, left, right, direction) -> np.ndarray:
    """
    Integrate Biot-Savart's law, dV = dl x r / (4 pi |r|^3), numerically along a horseshoe vortex of unit strength.
    The circulation comes from far downstream to the left vertex, runs to the right one, and goes back downstream.
    """
    nodes, weights = np.polynomial.legendre.leggauss(100)
    nodes, weights = (nodes + 1) / 2, weights / 2  # From 0 to 1

    def integrate(points, tangents):
        r = point - points
        integrand = np.cross(tangents, r) / np.linalg.norm(r, axis=1)[:, None] ** 3
        return weights @ integrand / (4 * np.pi)

    def integrate_trailing_leg(start):
        distances = nodes / (1 - nodes)  # From 0 to infinity
        return integrate(
            start + distances[:, None] * direction,
            tangents=direction / (1 - nodes[:, None]) ** 2,
        )

    leg = right - left
    return (
        integrate(left + nodes[:, None] * leg, tangents=np.tile(leg, (len(nodes), 1)))
        + integrate_trailing_leg(right)
        - integrate_trailing_leg(left)
    )


@pytest.mark.parametrize(
    "point",
    [(0.4, 0.1, 0.7), (-1, -1.5, -0.3), (2, 0.5, 1), (3, -2, 0.4)],
    ids=["above", "ahead", "above the wake", "beside the wake"],
)
def test_horseshoe_follows_from_biot_savarts_law(point):
    """With a swept bound leg that has dihedral, and trailing legs that are not parallel to an axis."""
    left, right = np.array([0.3, -1.1, 0.1]), np.array([-0.2, 0.9, 0.4])
    direction = np.array([3, 1, -2]) / 14**0.5
    velocity = get_horseshoe_velocity(
        point, left, right, trailing_vortex_direction=direction
    )
    expected = integrate_biot_savart(point, left, right, direction)
    assert velocity == pytest.approx(expected, rel=1e-6, abs=1e-9)
    # Only the direction counts, not its length (as a vector of zeros has none)
    longer = get_horseshoe_velocity(point, left, right, trailing_vortex_direction=3 * direction)
    assert longer == pytest.approx(velocity, rel=1e-14, abs=1e-15)
    with pytest.raises(ValueError, match="trailing_vortex_direction"):
        get_horseshoe_velocity(point, left, right, trailing_vortex_direction=np.zeros(3))
    with pytest.raises(ValueError, match="trailing_vortex_direction"):  # One direction for all, not one per point
        get_horseshoe_velocity(point, left, right, trailing_vortex_direction=np.ones((3, 2)))

    # A core that is much smaller than the distances changes nothing, and CasADi gives the same.
    cores = dict(
        vortex_core_radius=1e-8, solid_core_radius=0.05, bound_solid_core_radius=0.05
    )
    symbolic = calculate_induced_velocity_horseshoe(
        *cas.vertsplit(cas.MX(point)),
        *left,
        *right,
        trailing_vortex_direction=direction,
        **cores,
    )
    assert evaluate(symbolic) == pytest.approx(velocity, rel=1e-6, abs=1e-9)

    # Nor do derivatives see the length: they are zero along the direction
    torch = pytest.importorskip("torch")
    tensor = torch.tensor(direction, requires_grad=True)
    components = calculate_induced_velocity_horseshoe(*point, *left, *right, trailing_vortex_direction=tensor)
    (gradient,) = torch.autograd.grad(sum(components), tensor)
    assert float(gradient @ tensor) == pytest.approx(0, abs=1e-12 * float(gradient.norm()))
    # At a vertex, too, they are finite, as the quotients of the branches not taken are
    components = calculate_induced_velocity_horseshoe(
        *left, *left, *right, trailing_vortex_direction=tensor, vortex_core_radius=1e-8
    )
    (gradient,) = torch.autograd.grad(sum(components), tensor)
    assert bool(torch.isfinite(gradient).all())


def test_a_bound_leg_induces_nothing_on_itself():
    """
    At points on the bound leg, up to rounding, the velocity is that of the trailing legs alone. Exactly on it, it is
    also without a core.
    Computed with cancellation, |a||b| + a.b once made rounding noise of velocities of the order of the strength there.
    """
    left, right = (
        np.array([0.3127, -1.7431, 0.2219]),
        np.array([-0.5413, 1.2867, 0.4031]),
    )
    direction = np.array([3, 1, -2]) / 14**0.5
    points = left + np.linspace(0.05, 0.95, 19)[:, None] * (right - left)

    def trailing_leg(start):
        """A straight vortex of unit strength from `start` to infinity along `direction`."""
        r = points - start
        cross = np.cross(direction, r)
        factor = (1 + r @ direction / np.linalg.norm(r, axis=1)) / np.sum(cross**2, 1)
        return cross * factor[:, None] / (4 * np.pi)

    velocity = get_horseshoe_velocity(
        points.T,
        left,
        right,
        trailing_vortex_direction=direction,
        vortex_core_radius=1e-8,
    ).T
    assert velocity == pytest.approx(trailing_leg(right) - trailing_leg(left), abs=1e-9)
    middle = get_horseshoe_velocity((0.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 1.0, 0.0), vortex_core_radius=0)
    assert middle == pytest.approx([0, 0, -1 / (2 * np.pi)])  # The trailing legs' alone


def test_downwash_on_the_centerline_of_a_horseshoe():
    """
    A wing with positive lift (strength) has an upwash ahead of it and a downwash behind it, which far downstream is
    twice that of the trailing legs at the wing.
    """
    strength, semispan = 3, 2
    x = np.array([-1e3, -1, 1, 1e3])
    zeros = np.zeros(4)
    u, v, w = calculate_induced_velocity_horseshoe(
        x, zeros, zeros, 0, -semispan, 0, 0, semispan, 0, gamma=strength
    )
    assert w == pytest.approx(
        -strength / (2 * np.pi * semispan) * (1 + np.sqrt(x**2 + semispan**2) / x)
    )
    assert w[1] > 0 > w[2]
    assert [*u, *v] == pytest.approx([0] * 8)


@pytest.mark.parametrize("downstream", [(1, 0, 0), (0.6, 0, 0.8)], ids=["along x", "oblique"])
def test_far_behind_a_small_horseshoe(downstream):
    """
    Far behind a small horseshoe, on its centerline, the downwash is -(1 + |r| / x) / (2 pi h), with exact derivatives.
    |a| - a.u there, 1e6 semispans behind, cancelled to 4 of its 16 digits.
    """
    u, lateral = np.array(downstream, dtype=float), np.array([0.0, 1, 0])
    normal = np.cross(u, lateral)
    x, h = 1e3, 1e-3
    r = np.hypot(x, h)
    opti = asb.Opti()
    semispan = opti.parameter(value=h)
    velocity = calculate_induced_velocity_horseshoe(
        *(x * u), *(-semispan * lateral), *(semispan * lateral), trailing_vortex_direction=u
    )
    expected = -(1 + r / x) / (2 * np.pi * h)
    downwash = sum(c * n for c, n in zip(velocity, normal))
    assert opti.value(downwash) == pytest.approx(expected, rel=1e-9)
    numbers = get_horseshoe_velocity(x * u, -h * lateral, h * lateral, trailing_vortex_direction=u)
    assert numbers @ normal == pytest.approx(expected, rel=1e-9)
    slope = opti.value(opti.jacobian(downwash, semispan))
    assert float(slope) == pytest.approx((1 + x / r) / (2 * np.pi * h**2), rel=1e-9)


def test_ring_of_two_horseshoes():
    """
    Two horseshoes of opposite strengths, one behind the other, leave a square ring. On its axis, the velocity is
    that of the magnetic field of a square loop (D. J. Griffiths, "Introduction to Electrodynamics", 4th ed., 2013,
    Example 5.5, gives that of each side). Far away, it falls with the third power of the distance.
    """
    a, z = 0.5, np.array([0, 0.3, 1, 100])  # Half of a side, and distances
    back, front = [
        np.array(
            calculate_induced_velocity_horseshoe(
                *(0 * z, 0 * z, z), x, -a, 0, x, a, 0, gamma=strength
            )
        )
        for x, strength in ((-a, 1), (a, -1))
    ]
    velocity = back + front
    expected = -2 * a**2 / np.pi / ((a**2 + z**2) * np.sqrt(2 * a**2 + z**2))
    assert velocity[2] == pytest.approx(expected, rel=1e-6)
    assert velocity[2][-1] == pytest.approx(
        -((2 * a) ** 2) / (2 * np.pi * 100**3), rel=1e-4
    )
    assert velocity[:2] == pytest.approx(0, abs=1e-12)


def test_velocities_of_several_horseshoes_at_several_points():
    """Each row is a point and each column a vortex, as if each pair were computed alone."""
    points = np.array([[1, 0.2, 0.3], [-1, 0, 0.5]])
    lefts = np.array([[0, -1, 0], [0.5, -2, 0], [1, 0, 0.1]])
    rights = np.array([[0, 1, 0], [0.2, 2, 0], [1, 1, 0.3]])
    strengths = np.array([1, -2, 3])
    velocities = calculate_induced_velocity_horseshoe(
        *[points[:, [i]] for i in range(3)], *lefts.T, *rights.T, gamma=strengths
    )
    for i, point in enumerate(points):
        for j in range(3):
            assert [component[i, j] for component in velocities] == pytest.approx(
                strengths[j] * get_horseshoe_velocity(point, lefts[j], rights[j])
            )

    with pytest.raises(ValueError):
        calculate_induced_velocity_horseshoe(points[:, 0], 0, 0, *lefts[0], *rights[0])


@pytest.mark.parametrize("side", [1, -1])
def test_solid_core_of_the_trailing_legs(side):
    """
    Far downstream, each trailing leg is a line vortex with a speed of 1 / (2 pi r). Within the core, this falls by the
    factor S(r^2 / radius^2).
    """
    radius = 0.1
    distances = np.array([[0.01], [0.05], [0.1], [0.3]])
    downstream, right, up = np.array([[0.6, 0, 0.8], [0, 1, 0], [-0.8, 0, 0.6]])
    points = 1e3 * downstream + distances * (0.6 * right + 0.8 * up)

    # The other leg is so far away that it does not matter.
    vertices = [(0, 0, 0), side * -1e6 * right]
    if side == 1:
        vertices = vertices[::-1]
    velocity = calculate_induced_velocity_horseshoe(
        *points.T, *vertices[0], *vertices[1],
        trailing_vortex_direction=downstream, solid_core_radius=radius,
    )  # fmt: skip
    # On the right leg, the circulation goes downstream, so the vortex turns counterclockwise as seen from there.
    q = np.minimum((distances / radius) ** 2, 1 - 1e-9)
    speeds = np.where(distances < radius, smooth_step(q), 1) / (2 * np.pi * distances)
    expected = side * speeds * (-0.8 * right + 0.6 * up)
    # Apart from the bound leg, 1 km upstream, which induces up to 1e-4
    assert np.array(velocity) == pytest.approx(expected.T, rel=1e-3, abs=1e-4)


def test_solid_core_of_the_bound_leg():
    """Within the core, the velocity of the bound leg alone falls smoothly to zero. Beyond its ends, nothing changes."""
    left, right = np.array([0, -1, 0]), np.array([0, 1, 0])

    def get_difference(point):
        return get_horseshoe_velocity(
            point, left, right, bound_solid_core_radius=0.1
        ) - get_horseshoe_velocity(point, left, right)

    for distance in (0.02, 0.05, 0.2):
        # The velocity in the middle of a straight filament with a semispan of 1
        bound = np.array([1, 0, 0]) / (2 * np.pi * distance * np.sqrt(1 + distance**2))
        assert get_difference([0, 0, distance]) == pytest.approx(
            bound * ((smooth_step((distance / 0.1) ** 2) if distance < 0.1 else 1) - 1)
        )
    assert get_difference([0, 1.11, 0.001]) == pytest.approx(0)


def test_solid_core_changes_nothing_outside():
    """Where no point is inside a core, the velocities are those without one, to the last bit."""
    points = np.array([[1.0, 0.5, 0.3], [2.0, -3.0, 1.0]]).T
    left, right = np.array([0, -1, 0]), np.array([0, 1, 0])
    without = get_horseshoe_velocity(points, left, right)
    within = get_horseshoe_velocity(
        points, left, right, solid_core_radius=0.1, bound_solid_core_radius=(0.1, 0.2)
    )
    assert within.tobytes() == without.tobytes()


def test_solid_core_is_smooth():
    """
    The factor of the core has no kink at its edge (a Rankine core has one there, which misleads an optimizer): it is
    exactly 1 outside, and all of its derivatives vanish at the edge and on the axis. Its mean over q is 1/2, as for
    a Rankine core. Several radii end the core at the least of them, smoothly. No library gives NaN at the ends.
    """
    torch = pytest.importorskip("torch")

    def factor_and_derivatives(q, radius=1.0):
        q = torch.tensor(q, dtype=torch.float64, requires_grad=True)
        factor = _get_solid_core_factor(q, radius)
        (slope,) = torch.autograd.grad(factor, q, create_graph=True)
        (curvature,) = torch.autograd.grad(slope, q)
        return [float(x.detach()) for x in (factor, slope, curvature)]

    for q in (0.0, 1.0, 1 + 1e-12, 4.0):
        assert factor_and_derivatives(q) == [float(q > 0), 0, 0]
    for q in (1e-3, 1 - 1e-3):  # Both sides of the ends meet with value, slope and curvature
        assert factor_and_derivatives(q) == pytest.approx([float(q > 0.5), 0, 0], abs=1e-12)
    assert factor_and_derivatives(0.5) == pytest.approx([0.5, 2, 0])
    q = np.linspace(0.001, 0.999, 999)
    assert np.mean(_get_solid_core_factor(q, 1.0)) == pytest.approx(0.5)
    assert _get_solid_core_factor(0.01, np.inf) == 0

    # Two radii: the core ends at the smaller one, and the value is smooth where they cross
    assert _get_solid_core_factor(0.25, (0.5, 1.0)) == 1
    assert _get_solid_core_factor(0.04, (0.5, 3.0)) == pytest.approx(
        _get_solid_core_factor(0.04, 0.5), rel=1e-6
    )
    x = cas.MX.sym("x")
    factor = _get_solid_core_factor(0.36, (x, 1 - x))  # The radii cross at x = 0.5
    slope = cas.Function("f", [x], [cas.jacobian(factor, x)])
    assert float(slope(0.5 - 1e-6)) == pytest.approx(float(slope(0.5 + 1e-6)), abs=1e-4)
    for q in (0.0, 1.0, 1.01):
        derivatives = cas.Function("g", [x], [cas.gradient(_get_solid_core_factor(x, 1.0), x)])
        assert float(derivatives(q)) == 0


@pytest.mark.parametrize("leg", [(0, 0, 0), (0, 4.5e-4, 0)])
def test_second_derivatives_near_a_bound_core_in_single_precision(leg):
    """
    In single precision, with a core about the bound leg, the second derivatives by the point and the leg's ends are
    finite: for a leg that is a point (as a wing's bridge across a gap of zero at its root), and for a leg 0.45 mm long
    seen from 1 m, whose squared length |a|^2 - 2 a.b + |b|^2 cancelled to 0, in place of which 1e-18 made them NaN.
    """
    torch = pytest.importorskip("torch")

    def get_velocity(q):
        components = [q[i : i + 1] for i in range(9)]
        return torch.cat(
            calculate_induced_velocity_horseshoe(
                *components, vortex_core_radius=1e-8, bound_solid_core_radius=0.04
            )
        )

    angle = 2 * math.pi * 22 / 40
    direction = (math.cos(angle), 0.3 * math.sin(angle), math.sin(angle))
    distance = math.sqrt(sum(c * c for c in direction))
    q = torch.tensor([*(c / distance for c in direction), 0, 0, 0, *leg], dtype=torch.float32)
    hessian = torch.func.hessian(get_velocity)(q)
    assert hessian.dtype == torch.float32
    assert torch.isfinite(hessian).all()


def test_velocity_on_a_vortex_is_finite():
    """A control point may lie on a leg of another vortex. Without a core, the velocity is not a number there."""
    left, right = (0, -1, 0), (0, 1, 0)
    for point in (left, right, (0, 0, 0), (3, 1, 0), (3, -1, 0)):
        velocity = get_horseshoe_velocity(point, left, right, vortex_core_radius=1e-8)
        assert np.all(np.abs(velocity) < 1)  # The other two legs are at least 1 m away


def test_point_source():
    """A volume flux of `sigma` leaves the source, evenly in all directions, so the speed is sigma / (4 pi r^2)."""
    source, offset = np.array([1, 2, 3]), np.array([0.3, -0.4, 1.2])  # 1.3 m away
    velocity = calculate_induced_velocity_point_source(
        *(source + offset), *source, sigma=5
    )
    assert np.array(velocity) == pytest.approx(5 / (4 * np.pi * 1.3**2) * offset / 1.3)

    symbolic = calculate_induced_velocity_point_source(
        *cas.vertsplit(cas.MX(source + offset)), *source, sigma=5, viscous_radius=0.01
    )
    assert evaluate(symbolic) == pytest.approx(np.array(velocity), rel=1e-6)


def test_viscous_radius_of_a_point_source():
    """The speed is that of a potential flow, 1 / (4 pi r^2), except within about `viscous_radius`."""
    r = np.array([0.001, 0.01, 0.03, 0.1, 1])
    u, _, _ = calculate_induced_velocity_point_source(
        r, 0, 0, 0, 0, 0, viscous_radius=0.01
    )
    assert u * 4 * np.pi * r**2 == pytest.approx([0, 0.5, 1, 1, 1], abs=0.005)


@pytest.mark.parametrize("radius", [1e-8, 0.01])
@pytest.mark.parametrize("behind", [0.25, 25.0], ids=["1 chord", "100 chords"])
def test_core_of_a_trailing_leg_is_as_wide_all_along_it(radius, behind):
    """
    At a distance d from the line of a trailing leg, its core lowers the velocity by d^2 / (d^2 + r^2), as a Scully
    vortex, at 1 and at 100 chords of 0.25 m behind the start: half of it at d = r. It was on |a| - a.u, about
    d^2 / (2 x) at x behind the start, so that its radius grew to sqrt(2 x r): 7e-5 m one chord behind, for 1e-8 m.
    """
    for q in (0.1, 1.0, 10.0):
        point = (behind, 0.0, q * radius)  # Beside the left leg, along +x from the origin; the right one 1e6 m away

        def get_v(core):
            return calculate_induced_velocity_horseshoe(*point, 0, 0, 0, 0, 1e6, 0, vortex_core_radius=core)[1]

        # (The core of the vertex too: |a|^2 / (|a|^2 + r^2), 1 - 1.6e-3 at worst here)
        vertex = (behind**2 + (q * radius) ** 2) / (behind**2 + (q * radius) ** 2 + radius**2)
        assert get_v(radius) / get_v(0) == pytest.approx(q**2 / (q**2 + 1) * vertex, rel=1e-9)
