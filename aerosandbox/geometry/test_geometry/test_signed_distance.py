"""`signed_distance()` of wings, fuselages, propulsors, and airplanes: positive outside, negative inside, in meters."""

import warnings

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision

symmetric_airfoil = asb.KulfanAirfoil("naca0012")


def straight_wing(symmetric=False, chord=1.0, span=2.0):
    return asb.Wing(
        symmetric=symmetric,
        xsecs=[
            asb.WingXSec([0, 0, 0], chord, twist_deg=0, airfoil=symmetric_airfoil),
            asb.WingXSec([0, span, 0], chord, twist_deg=0, airfoil=symmetric_airfoil),
        ],
    )


def cylinder(radius=0.5, length=4.0):
    return asb.Fuselage(
        xsecs=[asb.FuselageXSec([x, 0, 0], radius=radius) for x in (0, length)]
    )


def ball(radius=1.0, n=60):
    """A sphere of cross-sections, from one pole to the other."""
    angles = onp.linspace(0, onp.pi, n)
    return asb.Fuselage(
        xsecs=[
            asb.FuselageXSec([-radius * onp.cos(a), 0, 0], radius=radius * onp.sin(a))
            for a in angles
        ]
    )


def test_cylinder():
    points = onp.array(
        [
            [2, 0, 0],  # On the axis
            [2, 0.3, 0],  # Inside
            [2, 0, 1.5],  # Above
            [-1, 0, 0],  # In front of the end face
            [5, 0.2, 0],  # Behind
            [-1, 0, 1.5],  # Beyond the edge
            [0.1, 0, 0],  # Inside, closer to the end
        ]
    )
    expected = [-0.5, -0.2, 1.0, 1.0, 1.0, 2**0.5, -0.1]
    assert cylinder().signed_distance(points) == pytest.approx(expected, abs=1e-6)


def test_points_where_a_whole_circle_is_closest():
    """On the axis of a round fuselage off the origin, and at the center of a ball: the depth, and derivatives of 1."""
    for y, z in [(1, 0), (0, 1), (1, 1)]:
        tube = asb.Fuselage(
            xsecs=[asb.FuselageXSec([x, y, z], radius=0.3) for x in (0, 4.0)]
        )
        on_axis = onp.array([[1, y, z], [1, y, z + 1e-14], [1, y + 0.2, z]], float)
        assert tube.signed_distance(on_axis) == pytest.approx(
            [-0.3, -0.3, -0.1], abs=1e-12
        )
    torch = pytest.importorskip("torch")
    center = torch.tensor([[1.0, 1, 1]], dtype=torch.float64, requires_grad=True)
    angles = onp.linspace(0, onp.pi, 60)
    sphere = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec([1 - onp.cos(a), 1, 1], radius=onp.sin(a)) for a in angles
        ]
    )
    depth = torch.as_tensor(sphere.signed_distance(np.adopt(center)))
    depth.sum().backward()
    assert depth.item() == pytest.approx(-1, abs=2e-3)
    assert center.grad is not None
    assert center.grad.norm().item() == pytest.approx(1)


def test_superellipse_near_its_tips():
    """An exponent below 2 has curvature without bound at the tips: Newton's method converges there, too."""
    body = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec([x, 1, 0.5], width=0.6, height=0.6, shape=1.5)
            for x in (0, 4.0)
        ]
    )
    points = onp.array([[3.04745, 1.59525, 0.50076], [3.57932, 0.99814, 1.05763]])
    angle = onp.linspace(0, 2 * onp.pi, 4_000_001)
    c, s = onp.cos(angle), onp.sin(angle)
    y, z = (0.3 * onp.sign(q) * onp.abs(q) ** (2 / 1.5) for q in (c, s))
    exact = [onp.hypot(y - p[1] + 1, z - p[2] + 0.5).min() for p in points]
    assert body.signed_distance(points) == pytest.approx(exact, abs=1e-12)


def test_gradient_near_the_axis():
    """Off the axis by little, in float64 and in float32: the derivatives are those of |p - axis| - radius."""
    torch = pytest.importorskip("torch")
    direction = onp.array([0.0, 0.6, 0.8])
    for dtype, off, tolerance in [
        (torch.float64, 3e-8, 1e-7),
        (torch.float32, 1e-2, 3e-5),
    ]:
        center = torch.tensor([1.0, 0.5], dtype=dtype, requires_grad=True)
        point = torch.tensor(
            [[1.3, 1 + off * direction[1], 0.5 + off * direction[2]]],
            dtype=dtype,
            requires_grad=True,
        )
        tube = asb.Fuselage(
            xsecs=[
                asb.FuselageXSec(
                    np.adopt(
                        torch.stack(
                            [torch.tensor(x, dtype=dtype), center[0], center[1]]
                        )
                    ),
                    radius=0.3,
                )
                for x in (0.0, 4.0)
            ]
        )
        torch.as_tensor(tube.signed_distance(np.adopt(point))).sum().backward()
        assert point.grad is not None and center.grad is not None
        assert point.grad.numpy().ravel() == pytest.approx(direction, abs=tolerance)
        assert center.grad.numpy() == pytest.approx(-direction[1:], abs=tolerance)


def _parts_with_ends():
    F = asb.FuselageXSec
    airfoil = asb.KulfanAirfoil("naca2412")
    wing_xsecs = [
        asb.WingXSec([0, 0, 0], 1, twist_deg=2, airfoil=airfoil),
        asb.WingXSec([0.3, 2, 0.2], 0.5, twist_deg=-2, airfoil=airfoil),
    ]
    return {
        "fuselage": asb.Fuselage(
            xsecs=[
                F([0, 0, 0], width=0.4, height=0.3),
                F([1, 0, 0.1], width=0.8, height=0.7, shape=2.5),
                F([3, 0, 0.1], width=0.5, height=0.5),
            ]
        ),
        "closed nose": asb.Fuselage(
            xsecs=[
                F([0, 0, 0], radius=0),
                F([0.5, 0, 0], radius=0.4),
                F([3, 0, 0], radius=0.2),
            ]
        ),
        "wing": asb.Wing(xsecs=wing_xsecs),
        "symmetric wing": asb.Wing(symmetric=True, xsecs=wing_xsecs),
        "propulsor": asb.Propulsor(
            xyz_c=[0, 0, 0], xyz_normal=[1, 0, 0], radius=0.5, length=1
        ),
    }


@pytest.mark.parametrize("name", list(_parts_with_ends()))
def test_split_ends(name):
    """Inside, the maximum of the three is the distance; outside, it has its sign."""
    part = _parts_with_ends()[name]
    low, high = (
        ([-0.3, -2.3, -0.3], [1.5, 2.3, 0.4])
        if "wing" in name
        else ([-0.5, -0.5, -0.5], [3.2, 0.5, 0.5])
    )
    points = onp.random.default_rng(3).uniform(low, high, (1500, 3))
    d = part.signed_distance(points)
    split = part.signed_distance(points, split_ends=True)
    assert split.shape == (1500, 3)
    inside = d < 0
    assert inside.sum() > 20
    assert split.max(axis=-1)[inside] == pytest.approx(d[inside], abs=1e-12)
    assert onp.all(split.max(axis=-1)[d > 1e-12] > 0)


def test_split_ends_derivatives_beside_the_rim():
    """Inside, on both sides of where the closest point switches from the end face to the side wall: each of the three
    is smooth, with exact derivatives by the points and by the geometry."""
    torch = pytest.importorskip("torch")

    def split(q, points):
        body = asb.Fuselage(
            xsecs=[
                asb.FuselageXSec([0, 0, 0], width=q[0], height=q[1]),
                asb.FuselageXSec([q[2], 0, 0], width=0.8, height=0.6, shape=2.5),
            ]
        )
        return body.signed_distance(points, split_ends=True)

    q0 = onp.array([0.5, 0.4, 2.0])
    ### Near the nose's rim (at y = 0.25 for x = 0): closer to the face, then closer to the wall
    points = onp.array([[0.02, 0.2, 0.01], [0.06, 0.2, 0.01], [0.04, 0.21, -0.02]])
    q = torch.tensor(q0, requires_grad=True)
    p = torch.tensor(points, requires_grad=True)
    torch.as_tensor(split(np.adopt(q), np.adopt(p))).sum().backward()
    h = 1e-6
    by_q = [
        (split(q0 + h * e, points).sum() - split(q0 - h * e, points).sum()) / 2 / h
        for e in onp.eye(3)
    ]
    by_p = sum(
        onp.outer(
            [
                (
                    split(q0, points + h * e)[i].sum()
                    - split(q0, points - h * e)[i].sum()
                )
                / 2
                / h
                for i in range(3)
            ],
            e,
        )
        for e in onp.eye(3)
    )
    assert q.grad is not None and p.grad is not None
    assert q.grad.numpy() == pytest.approx(by_q, abs=1e-6)
    assert p.grad.numpy() == pytest.approx(by_p, abs=1e-6)


def test_split_ends_needs_the_part_on_one_side_of_its_end_planes():
    """Where a wing turns back by more than 90 degrees, the three would call points inside it outside: an error."""
    airfoil = asb.KulfanAirfoil("naca0012")
    c_wing = asb.Wing(
        xsecs=[
            asb.WingXSec(xyz, chord, airfoil=airfoil)
            for xyz, chord in [
                ([0, 0.3, 0], 1),
                ([0.2, 1.5, 0], 0.6),
                ([0.3, 1.5, 0.4], 0.5),
                ([0.4, 1.0, 0.4], 0.4),
            ]
        ]
    )
    winglet_canted_in = asb.Wing(
        xsecs=[
            asb.WingXSec(xyz, chord, airfoil=airfoil)
            for xyz, chord in [
                ([0, 0, 0], 1),
                ([0.3, 1.5, 0], 0.6),
                ([0.6, 1.25, 0.43], 0.3),
            ]
        ]
    )
    for wing in (c_wing, winglet_canted_in):
        assert wing.signed_distance(onp.zeros((1, 3))).shape == (1,)
        with pytest.raises(ValueError, match="one side of the plane"):
            wing.signed_distance(onp.zeros((1, 3)), split_ends=True)


def test_ends_without_area_are_outside():
    """Beyond an end that is a line (of zero height or width), a point, or a plate, nothing is inside."""
    F = asb.FuselageXSec
    ends = [
        F([2, 0, 0], width=0.6, height=0),
        F([2, 0, 0], width=0, height=0.6),
        F([2, 0, 0], radius=0),
    ]
    points = onp.random.default_rng(4).uniform(
        [2, -0.5, -0.5], [2.6, 0.5, 0.5], (3000, 3)
    )
    for end in ends:
        body = asb.Fuselage(xsecs=[F([0, 0, 0], width=0.5, height=0.4), end])
        assert onp.all(body.signed_distance(points) > 0)
    plate_tip = asb.Wing(
        xsecs=[
            asb.WingXSec([0, 0, 0], 1, airfoil=asb.KulfanAirfoil("naca0012")),
            asb.WingXSec([0.2, 2, 0], 0.6, airfoil=asb.Airfoil("naca0000")),
        ]
    )
    beyond = onp.random.default_rng(5).uniform(
        [-0.3, 2, -0.1], [1.2, 2.5, 0.1], (3000, 3)
    )
    assert onp.all(plate_tip.signed_distance(beyond) > 0)


def test_airplane_does_not_split():
    airplane = asb.Airplane(fuselages=[cylinder()])
    with pytest.raises(TypeError, match="split"):
        airplane.signed_distance(onp.zeros(3), split_ends=True)


def test_sphere():
    rng = onp.random.default_rng(0)
    points = rng.uniform(-2, 2, (300, 3))
    exact = onp.linalg.norm(points, axis=1) - 1
    near = onp.abs(exact) < 0.02
    computed = ball().signed_distance(points)
    assert onp.all(onp.sign(computed[~near]) == onp.sign(exact[~near]))
    ### Up to the difference between the sphere and its cross-sections joined by straight lines
    assert computed == pytest.approx(exact, abs=1e-3)


def test_wing():
    wing = straight_wing()
    t = symmetric_airfoil.max_thickness()
    x_t = 0.3  # About where the thickness is largest
    points = onp.array(
        [
            [x_t, 1, 0],  # Inside, on the chord line
            [x_t, 1, 0.5],  # Above
            [-0.5, 1, 0],  # Ahead
            [1.5, 1, 0],  # Behind
            [x_t, 3, 0],  # Beyond the tip
            [x_t, -0.5, 0],  # Beyond the root
        ]
    )
    expected = [-t / 2, 0.5 - t / 2, 0.5, 0.5, 1, 0.5]
    assert wing.signed_distance(points) == pytest.approx(expected, abs=3e-3)


def test_airfoil_of_coordinates():
    """The spline through the coordinates, of its chart (`_chart`): points along its normals are that far from it."""
    airfoil = asb.Airfoil("naca2412")
    wing = asb.Wing(
        xsecs=[asb.WingXSec([0, y, 0], 1, twist_deg=0, airfoil=airfoil) for y in (0, 2)]
    )
    from aerosandbox.geometry import _chart

    (ring,) = _chart.spaced([_chart.chart_of(airfoil)], 400)
    tangent = onp.gradient(ring, axis=0)
    normal = onp.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    normal /= onp.linalg.norm(normal, axis=1, keepdims=True)
    thick = (ring[:, 0] > 0.02) & (ring[:, 0] < 0.9)  # Thicker than the offsets
    ring, normal = ring[thick], normal[thick]
    for offset in (0.002, -0.002):
        points = ring + offset * normal
        points = onp.stack([points[:, 0], onp.ones(len(points)), points[:, 1]], axis=1)
        assert wing.signed_distance(points) == pytest.approx(offset, abs=1e-6)


def test_plate_has_no_inside():
    plate = asb.Wing(
        xsecs=[
            asb.WingXSec([0, y, 0], 1, twist_deg=0, airfoil=asb.Airfoil("naca0000"))
            for y in (0, 2)
        ]
    )
    points = onp.random.default_rng(2).uniform(
        [-0.2, -0.2, -0.1], [1.2, 2.2, 0.1], (300, 3)
    )
    assert onp.all(plate.signed_distance(points) >= 0)
    ### Just above it near the leading edge, where the parameter of the curve has no speed
    near = onp.array([[0.001, 1, 0.0004], [0.001, 1, -0.0004]])
    assert plate.signed_distance(near) == pytest.approx([0.0004, 0.0004], abs=1e-9)


def test_symmetric_wing():
    wing = straight_wing(symmetric=True)
    points = onp.array([[0.3, 1, 0.2], [0.3, 0, 0], [0.3, 0, 0.2], [0.3, 2.5, 0]])
    mirrored = points * [1, -1, 1]
    d = wing.signed_distance(points)
    assert wing.signed_distance(mirrored) == pytest.approx(d)
    assert d[1] < -0.05  # The root is no end: the halves meet there
    assert d[2] == pytest.approx(d[0], abs=1e-6)
    assert d[3] == pytest.approx(0.5, abs=1e-3)


def test_tapered_twisted_wing_against_a_mesh():
    """A large taper and twist: points a little outside are outside."""
    airfoil = asb.KulfanAirfoil("naca2412")
    wing = asb.Wing(
        xsecs=[
            asb.WingXSec([0, 0, 0], 6, twist_deg=3, airfoil=airfoil),
            asb.WingXSec([8, 17, 1.5], 1.5, twist_deg=-2, airfoil=airfoil),
        ]
    )
    rings = onp.asarray(
        wing.mesh_body(chordwise_resolution=100, mesh_symmetric=False)[0]
    )
    rings = rings.reshape(-1, 2, 3)
    for t in (0.3, 0.6):
        ring = (1 - t) * rings[:, 0] + t * rings[:, 1]
        center = ring.mean(axis=0)
        outward = (ring - center) * [1, 0, 1]
        outward /= onp.linalg.norm(outward, axis=1, keepdims=True)
        assert onp.all(wing.signed_distance(ring + 0.03 * outward) > 0)
        assert onp.all(wing.signed_distance(ring - 0.01 * outward) < 0.005)


def test_a_point_alone_and_in_a_batch():
    wing = asb.Wing(
        xsecs=[
            asb.WingXSec(
                [0, 0, 0], 1, twist_deg=0, airfoil=asb.KulfanAirfoil("naca2412")
            ),
            asb.WingXSec(
                [0.1, 1, 0], 0.6, twist_deg=0, airfoil=asb.KulfanAirfoil("naca2412")
            ),
            asb.WingXSec(
                [0.3, 2, 0.2], 0.3, twist_deg=0, airfoil=asb.KulfanAirfoil("naca2412")
            ),
        ]
    )
    point = onp.array([0.25, 1.5, 0.06])
    alone = wing.signed_distance(point)
    assert onp.shape(alone) == ()
    for other in ([0.01, 1, 0.0], [0.95, 0.2, 0.0], [5, 5, 5]):
        assert wing.signed_distance(onp.array([other, point]))[1] == pytest.approx(
            alone
        )


def test_zero_chord_tip_with_jax():
    jax = pytest.importorskip("jax")
    wing = asb.Wing(
        xsecs=[
            asb.WingXSec([0, 0, 0], 1, twist_deg=0, airfoil=symmetric_airfoil),
            asb.WingXSec([0.5, 1, 0], 0, twist_deg=0, airfoil=symmetric_airfoil),
        ]
    )
    points = onp.array([[0.3, 0.0, 0.05], [0.5, 0.5, 0.02], [0.5, 1.2, 0.0]])
    gradients = jax.grad(lambda p: np.sum(wing.signed_distance(p)))(points)
    assert onp.all(onp.isfinite(onp.asarray(gradients)))


def test_symmetric_wing_with_jit():
    """With `jax.jit`, the root of a symmetric wing is no end, either."""
    jax = pytest.importorskip("jax")
    points = onp.array([[0.3, 0.005, 0.0]])
    expected = straight_wing(symmetric=True).signed_distance(points)
    computed = jax.jit(
        lambda span: straight_wing(symmetric=True, span=span).signed_distance(points)
    )(2.0)
    assert onp.asarray(computed) == pytest.approx(expected, rel=1e-5)
    assert expected[0] < -0.05


def test_steps_and_zero_chord():
    """The face of a step counts from both sides, and a tip of zero chord gives numbers."""
    body = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec([x, 0, 0], radius=r)
            for x, r in ((0, 0.15), (1, 0.15), (1, 0.3), (2, 0.3))
        ]
    )
    d = body.signed_distance(onp.array([[1.001, 0.25, 0], [0.99, 0.2, 0]]))
    assert d[0] == pytest.approx(-0.001, rel=0.05)  # Behind the step, inside
    assert d[1] == pytest.approx(0.01, rel=0.05)  # In front of it, outside
    wing = asb.Wing(
        xsecs=[
            asb.WingXSec([0, 0, 0], 1, twist_deg=0, airfoil=symmetric_airfoil),
            asb.WingXSec([0.5, 1, 0], 0, twist_deg=0, airfoil=symmetric_airfoil),
        ]
    )
    y = onp.array([0.5, 0.999, 1, 1.2])
    d = wing.signed_distance(onp.stack([0 * y + 0.5, y, 0 * y], axis=1))
    assert onp.all(onp.isfinite(d)) and d[-1] == pytest.approx(0.2, rel=0.05)


def test_pieces_of_a_fuselage_between_shapes():
    """
    The pieces of `subdivide_sections()` between different shapes lie on the straight surface (their outlines blend both
    superellipses), so their distance is that of the whole, also cut again, with `split_ends` and for a wide range of
    shapes. Before, each piece was a superellipse through its corners: 1.1e-2 m apart here; and the distance of the whole
    was NaN at a point of its surface, where the power of the smaller shape's chart overflowed.
    """
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec([0, 0, 0], width=0.8, height=0.5, shape=0.8),
            asb.FuselageXSec([1.5, 0, 0.2], width=1.2, height=0.9, shape=12),
            asb.FuselageXSec([2, 0, 0.2], width=0.9, height=1.0, shape=2),
            asb.FuselageXSec([3, 0, 0.3], radius=0),
        ]
    )
    mesh_points = onp.asarray(fuselage.mesh_body(tangential_resolution=60)[0])
    rng = onp.random.default_rng(5)
    points = mesh_points[rng.integers(0, len(mesh_points), 300)] + rng.normal(0, 0.05, (300, 3))
    d = fuselage.signed_distance(points)
    assert 50 < onp.sum(d < 0) < 250
    for pieces in (fuselage.subdivide_sections(4), fuselage.subdivide_sections(2).subdivide_sections(3)):
        assert pieces.signed_distance(points) == pytest.approx(d, abs=1e-12)
    split = fuselage.signed_distance(points, split_ends=True)
    assert fuselage.subdivide_sections(3).signed_distance(points, split_ends=True) == pytest.approx(split, abs=1e-12)
    ### Points of the pieces are on the surface
    on_pieces = onp.asarray(fuselage.subdivide_sections(5).mesh_body(tangential_resolution=40)[0])
    assert fuselage.signed_distance(on_pieces) == pytest.approx(0, abs=1e-12)
    fitted = fuselage.subdivide_sections(4)
    for xsec in fitted.xsecs:
        xsec.shape = xsec.shape  # Superellipses through the corners, as before
    assert onp.abs(fitted.signed_distance(points) - d).max() == pytest.approx(1.1e-2, rel=0.1)


def test_fuselages_of_stars_boxes_and_sheets():
    """
    Between very different shapes (box-like ones of 13 and 7.6, and stars of 0.5 to 0.8, whose tips are cusps), the
    points of the surface and of its pieces are at a distance of zero, and the pieces' distance is the whole's; beside a
    sheet (a section between cross-sections of no width, or of no width and a point), nothing is inside. Before: the
    distance missed points of the surface near the tips of stars by up to 3.7e-3 m (Newton's method ran across a cusp,
    and the chart of two stars moved at infinite speed there), had the wrong sign beyond them (the normals of a cusp's
    two sides cancel), and points up to 0.3 m beside a sheet were inside.
    """
    F = asb.FuselageXSec
    tilt = [1.0, -0.111, 0.102]
    bodies = [
        [
            F([1.078, -0.016, -0.179], width=0.476, height=0.228, shape=4.512),
            F([2.502, -0.167, 0.075], width=0.24, height=0.551, shape=13.098),
            F([3.344, 0.171, 0.088], width=0.886, height=0.644, shape=0.763),
            F([3.938, -0.171, -0.132], width=1.073, height=0.807, shape=0.615),
        ],
        [
            F([1.288, 0.163, 0.162], tilt, width=0.941, height=1.084, shape=3.741),
            F([2.347, -0.106, 0.039], tilt, width=0.788, height=0.919, shape=0.526),
            F([3.514, -0.002, -0.014], tilt, width=0.35, height=0.906, shape=0.671),
            F([4.69, 0.176, 0.097], tilt, width=0.505, height=0.888, shape=7.645),
        ],
    ]
    rng = onp.random.default_rng(0)
    for xsecs in bodies:
        whole = asb.Fuselage(xsecs=xsecs)
        pieces = whole.subdivide_sections(3)
        for part in (whole, pieces):
            on = onp.asarray(part.mesh_body(tangential_resolution=97)[0])
            assert whole.signed_distance(on) == pytest.approx(0, abs=1e-9)
        mesh = onp.asarray(whole.mesh_body(tangential_resolution=60)[0])
        points = mesh[rng.integers(0, len(mesh), 5000)] + rng.normal(0, 0.05, (5000, 3))
        assert pieces.signed_distance(points) == pytest.approx(whole.signed_distance(points), abs=1e-9)
    ### A sheet, from a cross-section of no width to a point
    up = [0.0, -0.176, 1.0]
    sheet = asb.Fuselage(
        xsecs=[
            F([0, 0, 0], xyz_up=up, radius=0),
            F([1.401, -0.027, 0.031], xyz_up=up, width=0.813, height=1.155, shape=1.879),
            F([2.004, -0.07, 0.177], xyz_up=up, width=0, height=0.428, shape=1.231),
            F([3.004, 0, 0], xyz_up=up, radius=0),
        ]
    )
    t = rng.uniform(0.05, 0.95, (2000, 1))
    beside = (1 - t) * onp.array([2.004, -0.07, 0.177]) + t * onp.array([3.004, 0, 0])
    beside[:, 1] += rng.choice([-1, 1], 2000) * rng.uniform(0.01, 0.3, 2000)
    beside[:, 2] += rng.uniform(-0.1, 0.1, 2000)
    assert onp.all(sheet.signed_distance(beside) > 0)


@pytest.mark.parametrize("shape", [0.5, 0.7, 0.9])
def test_near_the_tips_of_stars(shape):
    """
    Near the tips of stars (shapes below 1), no distance is more than that to the point of the surface beside it, and the
    pieces' is the whole's. Before, up to 1.1e7, 4.3e5 and 4.1e9 m here: at a tip, the closest point is at the end of
    the bracket of Newton's method on one side of it, where the distance is not stationary, and the last step in the
    inputs' library (`_closest()`) left the bracket along the other side's Taylor series. So it did beside a star of no
    width next to a blend of two shapes: 3.7e3 m for 0.38. And inside, the whole's missed the closest point by up to
    5e-5 m (13 of 1540 here), where it was beyond the sample next to the tip, on its far side (no start of Newton's
    method was there, as the samples were compared across the tip).
    """
    F = asb.FuselageXSec
    whole = asb.Fuselage(
        xsecs=[
            F([0, 0, 0], width=0.3, height=0.3, shape=shape),
            F([1, 0, 0.1], width=0.8, height=0.6, shape=shape),
            F([2.2, 0, 0.2], width=0.9, height=0.7, shape=1.5 * shape),
            F([3.2, 0, 0.1], width=0.4, height=0.4, shape=shape),
        ]
    )
    pieces = whole.subdivide_sections(24)
    angles = onp.concatenate([onp.linspace(-0.05, 0.05, 11) + a for a in onp.arange(4) * onp.pi / 2])
    rng = onp.random.default_rng(3)
    on, points = [], []
    for xsec in pieces.xsecs[2:-2:2]:
        ring = onp.stack(xsec.get_3D_coordinates(angles), axis=1)
        on.append(ring)
        points.append(ring + (ring - xsec.xyz_c) * rng.uniform(-0.3, 0.3, (len(angles), 1)))
    on, points = onp.concatenate(on), onp.concatenate(points)
    d = whole.signed_distance(points)
    assert onp.all(onp.abs(d) <= onp.linalg.norm(points - on, axis=1) + 1e-12)
    assert pieces.signed_distance(points) == pytest.approx(d, abs=1e-9)
    sheet = asb.Fuselage(
        xsecs=[
            F([0, 0, 0], radius=0),
            F([1.0, 0.05, 0.02], width=0.97, height=0.72, shape=8.92),
            F([2.0, -0.05, 0.1], width=0.0, height=0.31, shape=shape),
            F([2.8, 0, 0], radius=0),
        ]
    )
    points = onp.random.default_rng(0).normal(0, 0.4, (2000, 3)) + [1.4, 0, 0]
    assert sheet.subdivide_sections(3).signed_distance(points) == pytest.approx(sheet.signed_distance(points), abs=1e-9)


def _inside_slices(fuselage, points, n=4000):
    """Whether points are inside a fuselage whose cross-sections are normal to x: inside its outline at their x."""
    angles = onp.linspace(0, 2 * onp.pi, n, endpoint=False)
    rings = [onp.stack(x.get_3D_coordinates(angles), axis=1)[:, 1:] for x in fuselage.xsecs]
    x = [float(x.xyz_c[0]) for x in fuselage.xsecs]
    inside = onp.zeros(len(points), bool)
    for i in range(len(x) - 1):
        here = onp.flatnonzero((points[:, 0] > x[i]) & (points[:, 0] < x[i + 1]))
        t = ((points[here, 0] - x[i]) / (x[i + 1] - x[i]))[:, None, None]
        a = (1 - t) * rings[i] + t * rings[i + 1]  # (point, angle, 2)
        b = onp.roll(a, -1, axis=1)
        y, z = points[here, 1:2], points[here, 2:3]
        crosses = (a[..., 1] > z) != (b[..., 1] > z)
        at = a[..., 0] + (z - a[..., 1]) * (b[..., 0] - a[..., 0]) / onp.where(b[..., 1] == a[..., 1], 1, b[..., 1] - a[..., 1])
        inside[here] = onp.sum(crosses & (y < at), axis=1) % 2 == 1
    return inside


def test_sign_of_fuselages_by_themselves():
    """
    A point is inside a fuselage if it is inside the outline of the surface in its plane (`_inside()`), not by the
    normal at its closest point: so also near the tips of stars, the edges between sections, the rims of ends and
    beside sheets. Here, of random bodies of shapes from 0.5 to 30, with sheets and points, near their surface and
    farther away: the sign is that of the outlines, polygons of 4000 points (so, but within 1e-4 of the surface).
    Before, 0.7% of points from 0.003 to 0.3 m from the surface of 100 such bodies had the wrong sign.
    """
    F = asb.FuselageXSec
    rng = onp.random.default_rng(7)
    for _ in range(8):
        n = int(rng.integers(2, 6))
        x = onp.cumsum(rng.uniform(0.4, 1.5, n))
        xsecs = [
            F(
                [x[i], rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)],
                width=rng.uniform(0.1, 1.2) * (rng.random() > 0.15),
                height=rng.uniform(0.1, 1.2),
                shape=float(onp.exp(rng.uniform(onp.log(0.5), onp.log(30)))),
            )
            for i in range(n)
        ]
        fuselage = asb.Fuselage(xsecs=[F([0, 0, 0], radius=0), *xsecs, F([x[-1] + 0.8, 0, 0], radius=0)])
        mesh = onp.asarray(fuselage.mesh_body(tangential_resolution=80)[0])
        near = mesh[rng.integers(0, len(mesh), 2500)]
        points = near + rng.normal(0, 1, (2500, 1)) * rng.choice([0.01, 0.2], (2500, 1)) * rng.normal(0, 1, (2500, 3))
        for part in (fuselage, fuselage.subdivide_sections(3)):
            d = part.signed_distance(points)
            clear = onp.abs(d) > 1e-4
            assert onp.all((d < 0)[clear] == _inside_slices(fuselage, points)[clear])


def test_sign_of_tilted_fuselages_along_rays():
    """
    Where the cross-sections at the ends of a section tilt against each other between different shapes, its outlines
    are not planar: the point's plane is that of the blend of the ends' axes, and the outline there is where the
    rulings cross it (`_StraightOutlines._ruled()`). Along rays through random tilted bodies and their pieces, the sign
    changes only at the surface: where it flips between two samples 5 mm apart, they are at most 5 mm from it in all.
    Before (by the normals there), 591 of 4211 flips of rays through 100 such bodies were wrong (in 60 of them), at up
    to 1.9 m from the surface, and 6346 through their pieces.
    """
    F = asb.FuselageXSec
    rng = onp.random.default_rng(11)
    for _ in range(8):
        n = int(rng.integers(2, 5))
        x = onp.cumsum(rng.uniform(0.4, 1.5, n))
        xsecs = [
            F(
                [x[i], rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)],
                xyz_normal=[1.0, rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)],
                xyz_up=[rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), 1.0] if rng.random() < 0.5 else None,
                width=rng.uniform(0.1, 1.2) * (rng.random() > 0.15),
                height=rng.uniform(0.1, 1.2),
                shape=float(onp.exp(rng.uniform(onp.log(0.5), onp.log(30)))),
            )
            for i in range(n)
        ]
        fuselage = asb.Fuselage(xsecs=[F([0, 0, 0], radius=0), *xsecs, F([x[-1] + 0.8, 0, 0], radius=0)])
        mesh = onp.asarray(fuselage.mesh_body(tangential_resolution=60)[0])
        starts = mesh[rng.integers(0, len(mesh), 40)] + rng.normal(0, 0.05, (40, 3))
        directions = rng.normal(0, 1, (40, 3))
        directions /= onp.linalg.norm(directions, axis=1, keepdims=True)
        rays = starts[:, None] + 0.005 * onp.arange(300)[:, None] * directions[:, None]
        for part in (fuselage, fuselage.subdivide_sections(3)):
            d = part.signed_distance(rays)
            flips = onp.sign(d[:, 1:]) != onp.sign(d[:, :-1])
            assert onp.all((onp.abs(d[:, 1:]) + onp.abs(d[:, :-1]))[flips] <= 0.005 * (1 + 1e-6))
            assert onp.any(flips)


def test_tilted_cross_sections():
    """Cross-sections that are not normal to the axis: a point just outside is outside."""
    body = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec([0, 0, 0], xyz_normal=[1, 0, 0.4], radius=0.3),
            asb.FuselageXSec([1, 0, 0.2], xyz_normal=[1, 0.3, 0], radius=0.4),
        ]
    )
    points, _ = body.mesh_body(tangential_resolution=40)
    centers = onp.array([[0, 0, 0]] * 40 + [[1, 0, 0.2]] * 40)
    d = body.signed_distance(points + 0.01 * (points - centers))
    assert onp.all(d > 0) and onp.all(d < 0.01)
    ### Between them, 3 cm outside is outside (closer, the sign can be wrong: see `Airplane.signed_distance()`)
    rings = points.reshape(2, 40, 3)
    for t in (0.25, 0.5, 0.75):
        ring = (1 - t) * rings[0] + t * rings[1]
        outward = ring - ring.mean(axis=0)
        outward /= onp.linalg.norm(outward, axis=1, keepdims=True)
        assert onp.all(body.signed_distance(ring + 0.03 * outward) > 0)


def test_errors():
    with pytest.raises(ValueError):
        cylinder().signed_distance(onp.zeros(4))
    with pytest.raises(ValueError):
        asb.Fuselage(xsecs=[asb.FuselageXSec(radius=1)]).signed_distance(onp.zeros(3))


def test_propulsor():
    disk = asb.Propulsor(xyz_c=[0, 0, 0], xyz_normal=[-1, 0, 0], radius=1)
    points = onp.array([[0, 0.5, 0], [-0.3, 0.5, 0], [0, 2, 0], [1, 0, 2]])
    assert disk.signed_distance(points) == pytest.approx([0, 0.3, 1, 2**0.5])
    can = asb.Propulsor(xyz_c=[0, 0, 0], xyz_normal=[1, 0, 0], radius=1, length=2)
    assert can.signed_distance(onp.array([[1, 0, 0], [1, 0, 0.5]])) == pytest.approx(
        [-1, -0.5]
    )


def test_airplane_is_the_union_and_keeps_the_shape():
    airplane = asb.Airplane(
        wings=[straight_wing(symmetric=True)], fuselages=[cylinder(0.3)]
    )
    points = onp.random.default_rng(1).uniform(-1, 4, (2, 5, 3))
    d = airplane.signed_distance(points)
    assert d.shape == (2, 5)
    assert d == pytest.approx(
        onp.minimum(
            airplane.wings[0].signed_distance(points),
            airplane.fuselages[0].signed_distance(points),
        )
    )


def test_parts_in_frames():
    """
    A part placed by a frame: turning and moving it with its points leaves the distance as it was. A wing's
    `symmetric` may be None (as its parent), and a mirrored fuselage counts on both sides.
    """
    from scipy.spatial.transform import Rotation

    points = onp.random.default_rng(2).uniform(-0.5, 2.5, (200, 3))
    turn = Rotation.from_rotvec(onp.deg2rad(30) * onp.array([1, 1, 0]) / 2**0.5)
    frame = asb.Frame(xyz=[1, 0.5, 0.2], axis=[1, 1, 0], angle_deg=30)
    wing, fuselage = straight_wing(symmetric=None), cylinder(0.3, 2.0)
    for part, airplane in [
        (wing, asb.Airplane(wings=[asb.Wing(xsecs=wing.xsecs, frame=frame)])),
        (
            fuselage,
            asb.Airplane(fuselages=[asb.Fuselage(xsecs=fuselage.xsecs, frame=frame)]),
        ),
    ]:
        assert airplane.signed_distance(
            turn.apply(points) + [1, 0.5, 0.2]
        ) == pytest.approx(part.signed_distance(points), abs=1e-12)

    booms = asb.Airplane(
        fuselages=[
            asb.Fuselage(
                symmetric=True,
                frame=asb.Frame(xyz=[0, 1, 0]),
                xsecs=cylinder(0.3).xsecs,
            )
        ]
    )
    assert booms.signed_distance(
        onp.array([[1, -1.1, 0], [1, 1.1, 0], [1, 0, 0]])
    ) == pytest.approx([-0.2, -0.2, 0.7])


def _inside_mesh(points, mesh_points, faces):
    """Whether points are inside a closed mesh, by the winding number of its triangles."""
    a, b, c = (mesh_points[faces[:, i]][None] - points[:, None] for i in range(3))
    na, nb, nc = (onp.linalg.norm(v, axis=-1) for v in (a, b, c))
    numerator = onp.einsum("...i,...i", a, onp.cross(b, c))
    denominator = (
        na * nb * nc
        + onp.einsum("...i,...i", a, b) * nc
        + onp.einsum("...i,...i", b, c) * na
        + onp.einsum("...i,...i", c, a) * nb
    )
    return onp.abs(onp.sum(onp.arctan2(numerator, denominator), axis=1)) > onp.pi


def _closed(rings):
    """A closed mesh of triangles from rings of points, (ring, point, 3), with fans at the ends."""
    m, n = rings.shape[:2]
    points = onp.concatenate([rings.reshape(-1, 3), rings[[0, -1]].mean(axis=1)])
    i, j = (
        q.ravel() for q in onp.meshgrid(onp.arange(m - 1), onp.arange(n), indexing="ij")
    )
    k = (j + 1) % n
    j1 = onp.arange(n)
    k1 = (j1 + 1) % n
    faces = onp.concatenate(
        [
            onp.stack([i * n + j, i * n + k, (i + 1) * n + k], 1),
            onp.stack([i * n + j, (i + 1) * n + k, (i + 1) * n + j], 1),
            onp.stack([0 * j1 + m * n, k1, j1], 1),
            onp.stack([0 * j1 + m * n + 1, (m - 1) * n + j1, (m - 1) * n + k1], 1),
        ]
    )
    return points, faces


def folds_over(folds: bool, section: int):
    """Expect the warning that a wing's skin folds over in this section, if it does; else none."""
    if not folds:
        return warnings.catch_warnings(action="error")
    return pytest.warns(UserWarning, match=f"folds over in section {section} ")


@pytest.mark.parametrize("part", ["fuselage", "wing", "kinked wing"])
def test_sign_against_a_mesh(part):
    if part == "fuselage":
        shape = asb.Fuselage(
            xsecs=[
                asb.FuselageXSec([0, 0, 0], radius=0.05),
                asb.FuselageXSec([0.5, 0, 0.1], width=0.5, height=0.6, shape=3),
                asb.FuselageXSec([2, 0, 0.2], width=0.2, height=0.3),
            ]
        )
        rings = shape.mesh_body(tangential_resolution=200)[0].reshape(3, 200, 3)
    else:
        airfoil = asb.KulfanAirfoil("naca2412")
        ### (The kinked wing: sections of 3 and 5 mm beside a kink of 56 degrees in dihedral. The planes of the
        ### cross-sections there bisect the kink, so the far side of these sections runs backward: the loft folds.)
        sections = {
            "wing": [
                ([0, 0, 0], 1, 3),
                ([0.2, 1, 0.1], 0.7, 0),
                ([0.5, 2, 0.5], 0.4, -2),
            ],
            "kinked wing": [
                ([0, 0, 0], 1, 0),
                ([0.02, 1, 0], 0.9, -4),
                ([0.021, 1.003, 0], 0.9, -4),
                ([0.022, 1.005, 0.004], 0.9, -4),
                ([0.3, 1.6, 0.9], 0.5, -6),
            ],
        }[part]
        shape = asb.Wing(
            xsecs=[
                asb.WingXSec(xyz, chord, twist_deg=twist, airfoil=airfoil)
                for xyz, chord, twist in sections
            ]
        )
        with folds_over(part == "kinked wing", 1):
            rings = (
                shape.mesh_body(chordwise_resolution=200, mesh_symmetric=False)[0]
                .reshape(-1, len(sections), 3)
                .transpose(1, 0, 2)
            )
    mesh_points, faces = _closed(onp.asarray(rings, dtype=float))
    lower, upper = mesh_points.min(axis=0), mesh_points.max(axis=0)
    points = onp.random.default_rng(2).uniform(lower - 0.1, upper + 0.1, (600, 3))
    with folds_over(part == "kinked wing", 1):
        d = shape.signed_distance(points)
    inside = _inside_mesh(points, mesh_points, faces)
    clear = onp.abs(d) > 2e-3  # Both are approximations of the same surface
    assert onp.all((d < 0)[clear] == inside[clear])
    assert inside.mean() > 0.04


def test_sign_beside_folds_of_a_subdivided_wing():
    """Where a smooth wing is cut into many short sections, those beside a kink in dihedral fold (see above)."""
    airfoil = asb.KulfanAirfoil("naca4412")
    wing = asb.Wing(
        loft="smooth",
        xsecs=[
            asb.WingXSec(xyz, chord, twist_deg=twist, airfoil=airfoil, crease=crease)
            for xyz, chord, twist, crease in [
                ([0, 0, 0], 1.0, 4, False),
                ([0.2, -1.0, 0.05], 0.9, 1, False),
                ([0.5, -2.0, 0.3], 0.6, -3, True),
                ([0.7, -2.5, 0.6], 0.4, -5, False),
                ([0.8, -2.6, 0.9], 0.3, -5, False),
            ]
        ],
    ).subdivide_sections(192)
    points = onp.array(
        [
            [1.3319, -2.1336, -0.1327],
            [1.43498, -2.46893, -0.42036],
            [1.07473, -1.99279, 0.3233],
        ]
    )  # Behind the crease's trailing edge, and beside it
    with folds_over(True, 384):  # Beside the crease: the first of the third section's 192 pieces
        rings = (
            wing.mesh_body(chordwise_resolution=40, mesh_symmetric=False)[0]
            .reshape(-1, len(wing.xsecs), 3)
            .transpose(1, 0, 2)
        )
        d = wing.signed_distance(points)
    assert not onp.any(_inside_mesh(points, *_closed(onp.asarray(rings, float))))
    assert d == pytest.approx([0.5364, 0.9509, 0.0053], abs=1e-3)


def _airplane(q):
    """Dimensions: root chord, tip twist, fuselage width, propeller radius"""
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec([0, 0, 0], radius=0.1),
            asb.FuselageXSec([1, 0, 0], width=q[2], height=0.4, shape=4),
            asb.FuselageXSec([3, 0, 0.1], radius=0.05),
        ]
    )
    return asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        [0.5, 0.2, 0],
                        q[0],
                        twist_deg=2,
                        airfoil=asb.KulfanAirfoil("naca4412"),
                    ),
                    asb.WingXSec(
                        [0.7, 2, 0.2], 0.6, twist_deg=q[1], airfoil=symmetric_airfoil
                    ),
                ],
            )
        ],
        fuselages=[  # The pieces of one between shapes, which blend them (see `FuselageXSec._blend`), and one above
            fuselage.subdivide_sections(2),
            fuselage.translate([0, 0, 0.6]),
        ],
        propulsors=[asb.Propulsor(xyz_c=[-0.1, 0, 0], radius=q[3])],
    )


Q = onp.array([1.0, -2.0, 0.45, 0.6])
POINTS = onp.random.default_rng(3).uniform([-0.3, -2.5, -0.5], [2.5, 2.5, 0.5], (40, 3))
WEIGHTS = onp.random.default_rng(4).normal(size=len(POINTS))


def _total(q, points, part=None):
    shape = _airplane(q) if part is None else getattr(_airplane(q), part)[0]
    return np.sum(shape.signed_distance(points) * WEIGHTS)


def _finite_differences(part=None):
    h = 1e-6
    by_q = [
        (_total(Q + h * e, POINTS, part) - _total(Q - h * e, POINTS, part)) / 2 / h
        for e in onp.eye(4)
    ]
    shape = _airplane(Q) if part is None else getattr(_airplane(Q), part)[0]
    by_points = [
        (shape.signed_distance(POINTS + h * e) - shape.signed_distance(POINTS - h * e))
        / 2
        / h
        * WEIGHTS
        for e in onp.eye(3)
    ]
    return onp.array(by_q), onp.stack(by_points, axis=1)


def test_many_airplanes_with_torch_vmap():
    """A batch of airplanes of different sizes gives what each one gives alone."""
    torch = pytest.importorskip("torch")
    batch = onp.stack([Q, Q * [1.2, 0.5, 0.9, 1.1]])
    computed = torch.vmap(
        lambda q: torch.as_tensor(_airplane(np.adopt(q)).signed_distance(POINTS))
    )(torch.tensor(batch))
    expected = [_airplane(q).signed_distance(POINTS) for q in batch]
    assert computed.numpy() == pytest.approx(onp.stack(expected), abs=1e-10)


def test_derivatives_torch():
    torch = pytest.importorskip("torch")
    q = torch.tensor(Q, requires_grad=True)
    p = torch.tensor(POINTS, requires_grad=True)
    torch.as_tensor(_total(np.adopt(q), np.adopt(p))).backward()
    by_q, by_points = _finite_differences()
    assert q.grad is not None and p.grad is not None
    assert q.grad.numpy() == pytest.approx(by_q, abs=1e-5)
    assert p.grad.numpy() == pytest.approx(by_points, abs=1e-5)


def test_derivatives_jax():
    """Of a fuselage only: JAX compiles for long. (It compiles each operation, so a first call without `jit` is slower.)"""
    jax = pytest.importorskip("jax")
    with jax_in_double_precision():
        by_q, by_points = jax.jit(jax.grad(_total, (0, 1)), static_argnums=2)(
            Q, POINTS, "fuselages"
        )
    expected_q, expected_points = _finite_differences("fuselages")
    assert onp.asarray(by_q) == pytest.approx(expected_q, abs=1e-5)
    assert onp.asarray(by_points) == pytest.approx(expected_points, abs=1e-5)


def test_derivatives_opti():
    cas = pytest.importorskip("casadi")
    opti = asb.Opti()
    q = opti.variable(init_guess=Q, scale=1)
    p = opti.variable(init_guess=POINTS, scale=1)
    total = opti.casadi(_total(q, p))
    symbols = [cas.symvar(opti.casadi(v))[0] for v in (q, p)]
    f = cas.Function("f", symbols, [cas.gradient(total, s) for s in symbols])
    by_q, by_points = (onp.asarray(g).ravel() for g in f(Q, POINTS.ravel()))
    expected_q, expected_points = _finite_differences()
    assert by_q == pytest.approx(expected_q, abs=1e-5)
    assert by_points.reshape(POINTS.shape) == pytest.approx(expected_points, abs=1e-5)


@pytest.mark.parametrize("guess", [[0.5, 0.0], [3.0, 0.3], [-1.0, -0.2]])
def test_packing(guess):
    """The shortest cylinder around two boxes in a row reaches its known length from any first guess."""
    opti = asb.Opti()
    length = opti.variable(init_guess=2.0, lower=0.1)
    x = opti.variable(init_guess=guess[0])
    z = opti.variable(init_guess=guess[1])
    body = asb.Fuselage(
        xsecs=[asb.FuselageXSec([l, 0, 0], radius=0.3) for l in (0, length)]
    )
    corners = onp.array(
        [[i, j, k] for i in (0, 1) for j in (-0.1, 0.1) for k in (-0.1, 0.1)]
    )
    sizes = onp.array([[0.4, 1, 1], [0.6, 1, 1]])
    starts = np.stack([x, x + 0.4])
    points = np.stack(
        [
            np.stack(
                [
                    starts[i] + corners[:, 0] * sizes[i, 0],
                    corners[:, 1],
                    z + corners[:, 2],
                ],
                axis=1,
            )
            for i in range(2)
        ]
    )
    opti.subject_to(body.signed_distance(points) <= -0.02)
    opti.minimize(length)
    sol = opti.solve(verbose=False)
    assert sol(length) == pytest.approx(1.04, abs=2e-3)
    assert onp.all(sol(body.signed_distance(points)) <= -0.02 + 1e-6)


### Smooth lofts: the curved patches


_CANOPY = (2.0, 2.0, 3.5, 5.0, 2.5)  # Shapes of a fuselage: round at the nose, boxy behind it, rounder at the tail


def _smooth_fuselage(q=(1.0, 0.35), shapes=(2.5,) * 5, creases=()):
    """A pointed nose, and a tail that sweeps up; q: a scale of the sizes, and the height of the tail."""
    rows = ((0, 0, 0.0, 0.0), (0.3, 0.0, 0.4, 0.35), (1.0, 0.02, 0.6, 0.5), (2.0, 0.1, 0.5, 0.45), (2.8, 0.35, 0.15, 0.12))
    return asb.Fuselage(
        loft="smooth",
        xsecs=[
            asb.FuselageXSec(
                xyz_c=np.stack([x, 0 * q[1], z + (q[1] - 0.35) * (x / 2.8) ** 2]),
                width=w * q[0],
                height=h * q[0],
                shape=shape,
                crease=i in creases,
            )
            for i, ((x, z, w, h), shape) in enumerate(zip(rows, shapes))
        ],
    )


def _canopy(q=(1.0, 0.35), creases=()):
    return _smooth_fuselage(q, _CANOPY, creases)


_COORDINATES = [asb.Airfoil(name) for name in ("naca2412", "naca0012", "naca4415", "naca0009")]


def _smooth_wing(q=(1.0, 0.25), creases=(), airfoils=None):
    """Tapered, swept, twisted, with a dihedral that grows outboard, and two airfoils (or `airfoils`); q: a scale of
    the chords, and the height of the tip."""
    rows = (([0, 0, 0], 1.2, 2), ([0.15, 1.5, 0.0], 1.0, 1), ([0.3, 2.5, 0.08], 0.8, 0), ([0.5, 3.5, 0.25], 0.5, -2))
    return asb.Wing(
        symmetric=True,
        loft="smooth",
        xsecs=[
            asb.WingXSec(
                xyz_le=np.stack([le[0], le[1], le[2] + (q[1] - 0.25) * (le[1] / 3.5) ** 2]),
                chord=c * q[0],
                twist_deg=twist,
                airfoil=asb.KulfanAirfoil("naca0012" if i == 3 else "naca2412") if airfoils is None else airfoils[i],
                crease=i in creases,
            )
            for i, (le, c, twist) in enumerate(rows)
        ],
    )


def _wing_of_coordinates(q=(1.0, 0.25)):
    """`_smooth_wing()` with 4 different airfoils of coordinates."""
    return _smooth_wing(q, airfoils=_COORDINATES)


_SMOOTH_PARTS = {
    "fuselage": _smooth_fuselage,
    "fuselage of shapes": _canopy,  # Which change along the curve
    "wing": _smooth_wing,
    "wing of airfoils of coordinates": _wing_of_coordinates,
}


def _near(part, n, seed=0):
    """Points near the surface of a part, on both sides."""
    mesh_points = onp.asarray(part.subdivide_sections(4).mesh_body()[0])
    rng = onp.random.default_rng(seed)
    return mesh_points[rng.integers(0, len(mesh_points), n)] + rng.normal(0, 0.03, (n, 3))


@pytest.mark.parametrize("name", [*_SMOOTH_PARTS, "fuselage of shapes, with a crease"])
def test_smooth_loft_is_the_limit_of_its_pieces(name):
    """
    The straight pieces of a smooth part converge on its distance, as 1 / K^2 (with creases at the ends of a wing:
    the end frames of its pieces turn with the last piece, as 1 / K), with the same signs (where the pieces are as
    close as the points are to the surface: else, a wrong sign would make a gap of twice the distance). Also where
    the shapes of a fuselage change along the curve (with a crease where they differ on both sides, whose straight
    intervals' pieces blend both shapes, see `FuselageXSec._blend`); and where the airfoils are of coordinates, at 4, 8
    and 16 pieces (to 3e-5 at 32, as a probe).
    """
    if name == "fuselage of shapes, with a crease":
        part = _canopy(creases=(2,))
    else:
        part = _smooth_wing(creases=(0, 3)) if name == "wing" else _SMOOTH_PARTS[name]()
    n = 150 if name != "wing of airfoils of coordinates" else 60  # (Its distances take longest)
    points = _near(part, n)
    d = part.signed_distance(points)
    assert 0.1 * n < onp.sum(d < 0) < 0.9 * n
    gaps = []
    for k in (8, 16) if name != "wing of airfoils of coordinates" else (4, 8, 16):
        d_k = part.subdivide_sections(k).signed_distance(points)
        gaps.append(onp.max(onp.abs(d_k - d)))
    assert onp.all(onp.sign(d_k) == onp.sign(d))
    assert 0 < gaps[1] < 1e-3
    if name == "wing of airfoils of coordinates":
        assert gaps[0] > gaps[1] > gaps[2]
        assert gaps[2] < 1e-4
    else:
        assert gaps[0] / gaps[1] == pytest.approx(4, rel=0.15 if name in ("fuselage", "wing") else 0.25)


def test_smooth_loft_derivatives():
    """First and second derivatives by the points and the geometry: PyTorch against differences, and JAX, its `jit`,
    and an `Opti` against PyTorch."""
    torch = pytest.importorskip("torch")
    expected = {}
    for make in _SMOOTH_PARTS.values():
        q0 = onp.array([1.0, 0.35 if make in (_smooth_fuselage, _canopy) else 0.25])
        points = _near(make(q0), 12, seed=1)
        weights = onp.random.default_rng(2).normal(size=len(points))

        def total(q, p):
            return np.sum(make(q).signed_distance(p) * weights)

        def grads(q, p):
            q, p = (torch.tensor(x, requires_grad=True) for x in (q, p))
            by_q, by_p = torch.autograd.grad(torch.as_tensor(total(np.adopt(q), np.adopt(p))), (q, p))
            return by_q.numpy(), by_p.numpy()

        g_q, g_p = grads(q0, points)
        expected[make] = g_q, points, weights
        h = 1e-6
        by_q = [(total(q0 + h * e, points) - total(q0 - h * e, points)) / 2 / h for e in onp.eye(2)]
        assert g_q == pytest.approx(by_q, abs=1e-7)
        hessian = torch.autograd.functional.hessian(
            lambda q: torch.as_tensor(total(np.adopt(q), points)), torch.tensor(q0)
        ).numpy()
        by_differences = onp.stack([(grads(q0 + h * e, points)[0] - grads(q0 - h * e, points)[0]) / 2 / h for e in onp.eye(2)])
        assert hessian == pytest.approx(by_differences, abs=1e-6)
        part = make(q0)
        by_p = [(part.signed_distance(points + h * e) - part.signed_distance(points - h * e)) / 2 / h for e in onp.eye(3)]
        assert g_p == pytest.approx(onp.stack(by_p, axis=-1) * weights[:, None], abs=1e-6)

        opti = asb.Opti()
        q = opti.variable(init_guess=q0, scale=1)
        cas = pytest.importorskip("casadi")
        expression = opti.casadi(total(q, points))
        symbol = cas.symvar(opti.casadi(q))[0]
        f = cas.Function("f", [symbol], [expression, cas.gradient(expression, symbol), cas.hessian(expression, symbol)[0]])
        value, gradient, hessian_opti = (onp.asarray(x) for x in f(q0))
        assert value.item() == pytest.approx(total(q0, points), abs=1e-12)
        assert gradient.ravel() == pytest.approx(g_q, abs=1e-12)
        assert hessian_opti == pytest.approx(hessian, abs=1e-10)
    jax = pytest.importorskip("jax")
    for make in (_smooth_fuselage, _canopy):
        with jax_in_double_precision():
            by_torch, points, weights = expected[make]
            by_jax = jax.jit(jax.grad(lambda q: np.sum(make(q).signed_distance(points) * weights)))(
                jax.numpy.array([1.0, 0.35])
            )
        assert onp.asarray(by_jax) == pytest.approx(by_torch, abs=1e-12)


def test_smooth_loft_split_ends_and_ties():
    """split_ends inside is the distance, and a curve that bulges beyond an end's plane raises; at the centre of a
    smooth ball, the depth has finite derivatives."""
    for part in (_smooth_fuselage(), _smooth_wing()):
        points = _near(part, 300, seed=4)
        d = part.signed_distance(points)
        split = part.signed_distance(points, split_ends=True)
        assert split.max(axis=-1)[d < 0] == pytest.approx(d[d < 0], abs=1e-12)
        assert onp.all(split.max(axis=-1)[d > 1e-12] > 0)
    ### The curve through these centres passes x = 1.2 before it ends there; the sections themselves do not
    bulge = [asb.FuselageXSec(xyz_c=[x, 0, z], radius=0.1) for x, z in ((0, 0), (1, 0), (1.2, 0.6))]
    asb.Fuselage(xsecs=bulge).signed_distance(onp.array([[0.5, 0, 0]]), split_ends=True)
    with pytest.raises(ValueError, match="one side of the plane"):
        asb.Fuselage(loft="smooth", xsecs=bulge).signed_distance(onp.array([[0.5, 0, 0]]), split_ends=True)

    torch = pytest.importorskip("torch")
    angles = onp.linspace(0, onp.pi, 9)
    ball = asb.Fuselage(
        loft="smooth",
        xsecs=[asb.FuselageXSec(xyz_c=[1 - onp.cos(a), 1, 1], radius=onp.sin(a)) for a in angles],
    )
    center = torch.tensor([[1.0, 1, 1]], dtype=torch.float64, requires_grad=True)
    depth = torch.as_tensor(ball.signed_distance(np.adopt(center)))
    (gradient,) = torch.autograd.grad(depth.sum(), center)
    assert depth.item() == pytest.approx(-1, abs=0.01)
    assert gradient.norm().item() == pytest.approx(1)


def test_smooth_loft_finds_the_closest_point():
    """Near a pointed tail, where all of a cross-section is near, and in the tight bend of a C-wing, whose distance has
    two valleys in t: the closest point, which its pieces approach."""
    ends = [(0, 0, 0, 0, [0, 0, 1]), (0.1, 0, 0.3, 0.25, [0, 0.1, 1]), (0.9, 0.02, 0.6, 0.5, [0, 0.3, 1]),
            (1.0, 0.03, 0.62, 0.5, [0, 0.4, 1]), (2.4, 0.3, 0.3, 0.2, [0, -0.2, 1]), (2.9, 0.5, 0.0, 0.0, [0, 0, 1])]
    pointed = asb.Fuselage(
        loft="smooth",
        xsecs=[
            asb.FuselageXSec(xyz_c=[x, 0.1 * x, z], width=w, height=h, shape=3.0, xyz_up=up)
            for x, z, w, h, up in ends
        ],
    )
    on_surface = onp.array([[2.8702119010920346, 0.2985003242012192, 0.48916836806060443]])  # Was -6.9e-4
    assert pointed.signed_distance(on_surface) == pytest.approx([0], abs=1e-9)
    K = asb.KulfanAirfoil
    c_wing = asb.Wing(
        symmetric=True,
        loft="smooth",
        xsecs=[
            asb.WingXSec(xyz_le=le, chord=c, twist_deg=twist, airfoil=K(name))
            for le, c, twist, name in [
                ([0, 0, 0], 1.0, 3, "naca0024"),
                ([0.3, 2.0, 0.0], 0.8, 1, "naca0024"),
                ([0.35, 2.05, 0.1], 0.7, 0, "naca0012"),
                ([0.45, 2.2, 0.8], 0.5, 0, "naca0006"),
                ([0.6, 1.6, 0.9], 0.4, 2, "naca0006"),
            ]
        ],
    )
    ### Their bends fold the pieces of this C-wing and this winglet, which the signed distances warn of (see
    ### `Wing._check_folds()`), but they are the distances to the surfaces
    with pytest.warns(UserWarning, match="folds over"):
        in_the_bend = onp.array([[0.93515546, 2.00560421, 0.03380843]])  # Was 4.98e-3
        assert c_wing.signed_distance(in_the_bend) == pytest.approx(
            c_wing.subdivide_sections(128).signed_distance(in_the_bend), abs=5e-6
        )
        ### Behind a corner of the trailing-edge face, where the surface does not move with p (was 4.7035e-3); and
        ### inside, closest to the inner skin of the bend, which runs backward through the planes of the cross-sections
        ### there (was +0.060349, and -0.060349 where its airfoils followed the curve): as the pieces converge
        behind, inside = onp.array([[1.0897, -2.0411, 0.0204]]), onp.array([[0.61757223, 1.94008026, 0.00019449]])
        assert c_wing.signed_distance(behind) == pytest.approx([4.4860e-3], abs=2e-7)
        assert c_wing.signed_distance(inside) == pytest.approx([-0.060351], abs=2e-6)
        blended = asb.Wing(
            symmetric=True,
            loft="smooth",
            xsecs=[
                asb.WingXSec(xyz_le=le, chord=c, twist_deg=twist, airfoil=K("naca2410"))
                for le, c, twist in [([0, 0, 0], 1, 2), ([0.2, 1.5, 0], 0.8, 0), ([0.35, 1.9, 0.1], 0.6, -1),
                                     ([0.45, 2, 0.4], 0.4, -2), ([0.55, 2, 0.7], 0.3, -2)]
            ],
        )
        assert blended.signed_distance(onp.array([[0.95324417, 1.88510792, 0.10231083]])) == pytest.approx(
            [8.7916e-4], abs=2e-8
        )  # Was -1.0570e-3
        ### A long interval that bends back inward after a short one: points on the surface (vertices of its pieces)
        tight = asb.Wing(
            symmetric=True,
            loft="smooth",
            xsecs=[
                asb.WingXSec(xyz_le=le, chord=c, twist_deg=twist, airfoil=K("naca0008"))
                for le, c, twist in [([0, 0, 0], 1, 2), ([0.1, 2, 0], 0.8, 0), ([0.15, 2.05, 0.05], 0.6, 0), ([0.2, 1.2, 0.6], 0.4, -3)]
            ],
        )
        on_tight = onp.array([[0.33503718, -2.02948538, 0.04208622], [0.8965, -2.0042, -0.0006]])  # Were -2.2e-3, -1.8e-3
        assert onp.all(onp.abs(tight.signed_distance(on_tight)) < 3e-5)


def test_smooth_loft_with_a_curved_root_is_cut_as_its_pieces():
    """
    A symmetric smooth wing that curves at its root is cut there by the plane of symmetry as its straight pieces
    (`mesh_body()`) are, over the first of them: its root lies on y = 0, and the halves meet.
    """
    airfoil = asb.KulfanAirfoil("naca2412")
    wing = asb.Wing(
        symmetric=True,
        loft="smooth",
        xsecs=[
            asb.WingXSec(xyz, chord, twist_deg=twist, airfoil=airfoil)
            for xyz, chord, twist in [([0, 0, 0], 1.0, 3), ([0.1, 1.0, 0.35], 0.8, 1), ([0.3, 2.0, 0.6], 0.5, -1)]
        ],
    )
    pieces = wing.subdivide_sections(4)
    root = onp.asarray(pieces.mesh_body(mesh_symmetric=False)[0], float)[:: len(pieces.xsecs)]
    assert root[:, 1] == pytest.approx(0, abs=1e-15)
    ### (The pieces' root is cut along the first piece, the curve's along its tangent: they differ by their sag)
    assert wing.signed_distance(root) == pytest.approx(0, abs=5e-4)
    assert wing.signed_distance(root * [1, -1, 1]) == pytest.approx(wing.signed_distance(root), abs=1e-15)
    points = onp.random.default_rng(0).uniform([-0.05, -0.05, -0.15], [1.05, 0.05, 0.15], (300, 3))
    d, d_pieces = wing.signed_distance(points), pieces.signed_distance(points)
    assert d == pytest.approx(d_pieces, abs=2e-3)  # Their sag
    clear = onp.abs(d_pieces) > 2e-3
    assert onp.all((d < 0)[clear] == (d_pieces < 0)[clear])
    assert wing.volume() == pytest.approx(pieces.volume(), rel=2e-3)
    ### Given from the tip, the same wing: cut at its root, the last cross-section (was 1.5e-4 more)
    tip_first = wing._reversed()
    assert tip_first.volume() == pytest.approx(wing.volume(), rel=1e-13)
    assert tip_first.mass_properties(density=1).x_cg == pytest.approx(wing.mass_properties(density=1).x_cg, rel=1e-12)
    assert tip_first.signed_distance(points) == pytest.approx(d, abs=1e-12)


def test_smooth_loft_sag_bounds(monkeypatch):
    """The bound of how far the curved surface is from its straight pieces holds, and is not far above it."""
    import aerosandbox.geometry._signed_distance as sd

    lofts = {}
    original = sd.signed_distance_to_loft

    def keep(points, loft, split_ends=False):
        lofts[len(lofts)] = loft
        return original(points, loft, split_ends)

    monkeypatch.setattr(sd, "signed_distance_to_loft", keep)
    for make in _SMOOTH_PARTS.values():
        make().signed_distance(onp.zeros((1, 3)))
    for loft in lofts.values():
        curve, curves = loft.curve, loft.curves
        first = curves.ends()[0]
        data = first if curve.per_section else curves.xsec_data()
        if curve.tangent_data is not None:  # And the tangents' (`_Curve.shape_slots`)
            data = onp.concatenate([data, curve.tangent_data])
        lo, hi = curves.ranges(first)
        bounds = sd._sag_bounds(curve, curves, curve.coefficients, curve.values, data, 4)
        for i in onp.flatnonzero(curve.curved):
            for j in range(4):
                p, s = onp.meshgrid(onp.linspace(0, 1, 40), onp.linspace(0, 1, 11), indexing="ij")
                for piece in range(first.shape[1]):
                    param = lo[i, piece] + p.ravel() * (hi[i, piece] - lo[i, piece])
                    gathered = sd._gather_curve(
                        curve, curve.coefficients, curve.values, data, onp.full(p.size, i), onp.full(p.size, piece)
                    )
                    X = sd._curved_patch(curve, curves, *gathered, param, (j + s.ravel()) / 4)[0].reshape(40, 11, 3)
                    line = (1 - s[..., None]) * X[:, :1] + s[..., None] * X[:, -1:]
                    sag = onp.linalg.norm(X - line, axis=-1).max()
                    assert sag <= bounds[i, j] < 100 * sag + 1e-12


def test_smooth_left_wings_in_both_orders():
    """A smooth left wing, from root to tip or from tip to root (twist, dihedral, a crease), is the mirror image of the
    right one, and its pieces approach it."""
    rows = [([0, 0, 0], 1.0, 4), ([0.2, 1.0, 0.05], 0.9, 1), ([0.5, 2.0, 0.3], 0.6, -3), ([0.7, 2.5, 0.6], 0.4, -5)]

    def wing(side, reverse=False):
        xsecs = [
            asb.WingXSec(
                xyz_le=[le[0], side * le[1], le[2]], chord=c, twist_deg=twist,
                airfoil=asb.KulfanAirfoil("naca4412"), crease=i == 2,
            )
            for i, (le, c, twist) in enumerate(rows)
        ]
        return asb.Wing(loft="smooth", xsecs=xsecs[::-1] if reverse else xsecs)

    right = wing(1)
    points = _near(right, 150, seed=5)
    d = right.signed_distance(points)
    assert 20 < onp.sum(d < 0) < 130
    for reverse in (False, True):
        left = wing(-1, reverse)
        assert left.signed_distance(points * [1, -1, 1]) == pytest.approx(d, abs=1e-9), reverse
        pieces = left.subdivide_sections(16).signed_distance(points * [1, -1, 1])
        assert onp.abs(pieces - d).max() < 1e-3
        assert onp.all(onp.sign(pieces) == onp.sign(d))


@pytest.mark.parametrize("loft", ["straight", "smooth"])
@pytest.mark.parametrize("kulfan", [False, True])
def test_beyond_the_trailing_edge_is_outside(loft, kulfan):
    """
    Below, above and behind the trailing edge, points are outside, also where the closest point is the trailing edge's
    corner, where the curve's parameter (the angle of `_chart`) has no speed: the tangent there is its second
    derivative, backward at the end of its range. (It was forward, so points under a trailing edge were inside. And
    in a smooth loft, the airfoils followed the 4 weights of the curve, some negative, so between these three, whose
    trailing edges differ in thickness, the trailing edge's corners crossed.)
    """
    airfoils = [asb.Airfoil(name) for name in ("sd7037", "e423", "naca0012")]
    if kulfan:
        airfoils = [a.to_kulfan_airfoil() for a in airfoils]
    wing = asb.Wing(loft=loft, xsecs=[
        asb.WingXSec([0.05 * i, i, 0.03 * i * i], 1 - 0.2 * i, airfoil=a) for i, a in enumerate(airfoils)
    ])
    x = onp.array([0.99, 0.995, 0.999, 1.0, 1.01])
    z = onp.array([-0.1, -0.05, -0.02, 0.05, 0.1])
    X, Z = onp.meshgrid(x, z)
    points = onp.stack([0.05 * 0.5 + X.ravel() * 0.9, 0.5 + 0 * X.ravel(), 0.03 * 0.25 + Z.ravel()], axis=1)
    assert onp.all(wing.signed_distance(points) > 0)


@pytest.mark.parametrize("airfoil", ["naca2412, its trailing edge opened", "e423"])
def test_far_behind_the_trailing_edge_is_outside(airfoil):
    """
    Points from 0.01 to 1 chord behind the trailing edge of a tapered wing are outside: also where a side turns up
    sharply at the trailing edge and crosses its face (naca2412 of the database, its end points moved apart by 0.01),
    where the normals at the closest point faced away from the point (5 of 9 were inside), and beside the root, where the
    sharp trailing edge meets the end face at a small angle (e423: the sum of the normals there pointed in).
    """
    if airfoil == "e423":
        af = asb.Airfoil("e423")
    else:
        points = onp.asarray(asb.Airfoil("naca2412").coordinates, float).copy()
        points[0, 1], points[-1, 1] = points[0, 1] + 0.005, points[-1, 1] - 0.005
        af = asb.Airfoil("opened", coordinates=points)
    wing = asb.Wing(xsecs=[asb.WingXSec([0, y, 0], c, airfoil=af) for y, c in ((0, 1.0), (1, 0.7))])
    z_te = float(onp.mean(onp.asarray(af.coordinates, float)[[0, -1], 1]))
    q = onp.array([[c + dx, y, z_te * c + dz] for y, c in ((0.25, 0.925), (0.5, 0.85)) for dx in (0.01, 0.1, 1.0)
                   for dz in (-0.003, 0.0, 0.003)])  # fmt: skip
    assert onp.all(wing.signed_distance(q) > 0)


def _signs_round_ten_wings(n: int = 200, seed: int = 0):
    """
    n random points round each of ten wings, straight and smooth (thin, cusped, blunt, twisted, tip first, pointed tips,
    one airfoil or several): the sign of `signed_distance()` is that of a fine mesh of the same surface (its rulings, or
    the pieces of a smooth loft, 32 to an interval), wherever the two can't differ (farther than 3e-4 of the chord from the surface).
    Half the points are in the box of the wing, a chord wider on each side (points half a meter behind the sharp trailing
    edge at a root were inside: see `test_far_behind_the_trailing_edge_is_outside`), a third near the surface, a sixth
    near the trailing edge. (In a smooth loft of airfoils of different trailing edges, points under the trailing edge
    were inside: see `test_beyond_the_trailing_edge_is_outside`.)
    """
    K = asb.KulfanAirfoil
    blunt = K("naca2412")
    blunt.TE_thickness = 0.02
    thin, cusped, sharp = asb.Airfoil("naca0006"), asb.Airfoil("n64012"), asb.Airfoil("sd7037")

    def wing(loft, sections, symmetric=False):  # (x, y, z, chord, twist, airfoil)
        return asb.Wing(loft=loft, symmetric=symmetric, xsecs=[
            asb.WingXSec([x, y, z], c, twist_deg=t, airfoil=a) for x, y, z, c, t, a in sections])  # fmt: skip

    e423, naca0012 = asb.Airfoil("e423"), asb.Airfoil("naca0012")
    wings = [
        wing("straight", [(0, 0, 0, 1, 2, thin), (0.3, 1.5, 0.1, 0.5, -3, thin)]),
        wing("smooth", [(0, 0, 0, 1, 0, thin), (0.1, 0.8, 0.05, 0.8, 2, cusped), (0.3, 1.5, 0.3, 0.5, -2, thin)]),
        wing("straight", [(0, 0, 0, 1, 0, cusped), (0.1, 1, 0.1, 0.6, 0, sharp)], symmetric=True),
        wing("smooth", [(0.05 * i, i, 0.03 * i * i, 1 - 0.2 * i, 0, a) for i, a in enumerate([sharp, e423, naca0012])]),
        wing("straight", [(0, 0, 0, 1, 4, blunt), (0.2, 1, 0, 0.7, 0, K("naca0012"))]),
        wing("smooth", [(0, 0, 0, 1, 4, blunt), (0.1, 0.7, 0.1, 0.8, 0, K("naca0012")), (0.3, 1.4, 0.4, 0.5, -3, blunt)],
             symmetric=True),
        wing("straight", [(0, 0, 0, 1, 12, naca0012), (0.3, 1, 0.1, 0.8, -8, e423)]),
        wing("smooth", [(0.3, 1.5, 0.3, 0.4, -3, e423), (0.1, 0.8, 0.05, 0.8, 3, naca0012), (0, 0, 0, 1, 5, sharp)]),
        wing("straight", [(0, 0, 0, 1, 0, sharp), (0.5, 1, 0.1, 0.0, 0, naca0012)], symmetric=True),
        wing("smooth", [(0, 0, 0, 1, 0, K("naca4412")), (0.2, 0.8, 0.05, 0.7, -2, K("naca0008")),
                        (0.6, 1.3, 0.2, 0.0, -4, K("naca0012"))]),
    ]  # fmt: skip
    rng = onp.random.default_rng(seed)
    for k, shape in enumerate(wings):
        pieces = shape.subdivide_sections(32) if shape.loft == "smooth" else shape  # Those of a straight wing: below
        rings = (pieces.mesh_body(chordwise_resolution=100, mesh_symmetric=False)[0]
                 .reshape(-1, len(pieces.xsecs), 3).transpose(1, 0, 2))  # fmt: skip
        if shape.loft == "straight":  # Its rulings, 32 to an interval (its pieces are not on them where the twist changes)
            t = onp.linspace(0, 1, 33)[:-1, None, None]
            rings = onp.concatenate([*((1 - t) * a + t * b for a, b in zip(rings[:-1], rings[1:])), rings[-1:]])
        mesh_points, faces = _closed(onp.asarray(rings, dtype=float))
        lower, upper = mesh_points.min(axis=0), mesh_points.max(axis=0)
        c = max(float(x.chord) for x in shape.xsecs)
        points = [
            rng.uniform(lower - c, upper + c, (n // 2, 3)),  # In the box of the wing, a chord wider on each side
            mesh_points[rng.integers(0, len(mesh_points), n // 3)] + rng.normal(0, 0.02, (n // 3, 3)),
            onp.concatenate(rings[:, [0, -1]])[rng.integers(0, 2 * len(rings), n // 6)] + rng.normal(0, 0.01, (n // 6, 3)),
        ]
        points = onp.concatenate(points)
        if shape.symmetric:
            points[:, 1] = onp.abs(points[:, 1])
        d = onp.asarray(shape.signed_distance(points), dtype=float)
        inside = onp.concatenate([_inside_mesh(p, mesh_points, faces) for p in onp.array_split(points, 20)])
        clear = onp.abs(d) > 3e-4
        assert clear.mean() > 0.9
        wrong = onp.flatnonzero(((d < 0) != inside) & clear)
        assert len(wrong) == 0, (k, points[wrong[:5]], d[wrong[:5]])
        assert 0.05 < inside.mean() < 0.6


def test_sign_round_ten_wings_against_a_fine_mesh():
    """`_signs_round_ten_wings()`, with 100 points round each wing (and 2,000 once, when it was written)."""
    _signs_round_ten_wings(100)
