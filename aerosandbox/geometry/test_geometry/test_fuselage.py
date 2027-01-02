import casadi as cas
import pytest
import numpy as onp

import aerosandbox as asb
import aerosandbox.numpy as np


def test_elliptic_fuselage():
    """A straight fuselage with a width of 0.4 m and a height of 0.6 m, against the formulas for an ellipse."""
    xsecs = [
        asb.FuselageXSec(xyz_c=[x, 0, 1], width=0.4, height=0.6) for x in (1, 3, 5)
    ]
    fuselage = asb.Fuselage(name="Pod", xsecs=xsecs)
    area = np.pi / 4 * 0.4 * 0.6
    # Ramanujan's formula for the perimeter
    h = ((0.6 - 0.4) / (0.6 + 0.4)) ** 2
    perimeter = np.pi / 2 * (0.4 + 0.6) * (1 + 3 * h / (10 + (4 - 3 * h) ** 0.5))

    assert fuselage.length() == pytest.approx(4)
    assert fuselage.volume() == pytest.approx(4 * area)
    assert fuselage.area_base() == pytest.approx(area)
    assert fuselage.area_wetted() == pytest.approx(4 * perimeter, rel=3e-3)
    assert fuselage.area_projected("XY") == pytest.approx(4 * 0.4)
    assert fuselage.area_projected("XZ") == pytest.approx(4 * 0.6)
    assert xsecs[0].xsec_perimeter() == pytest.approx(perimeter, rel=3e-3)
    assert xsecs[0].equivalent_radius("area") == pytest.approx((area / np.pi) ** 0.5)
    assert xsecs[0].equivalent_radius("perimeter") == pytest.approx(
        perimeter / (2 * np.pi), rel=3e-3
    )
    # The planes by the names of `Wing.area()`, too
    assert [fuselage.area_projected(p) for p in ("xy", "top", "xz", "side")] == pytest.approx([1.6, 1.6, 2.4, 2.4])
    assert fuselage.x_centroid_projected("side") == pytest.approx(3)
    with pytest.raises(ValueError, match=r"must be one of \('XY', 'xy', 'top', 'XZ', 'xz', 'side'\)"):
        fuselage.area_projected("other")  # ty: ignore[invalid-argument-type]  # Not an option, on purpose
    with pytest.raises(ValueError, match="Bad value"):
        xsecs[0].equivalent_radius("other")  # ty: ignore[invalid-argument-type]  # Not an option, on purpose
    assert "Pod" in repr(fuselage)

    # With `symmetric=True`, a nacelle on each side: its measures count both, as a wing's, and its fineness ratio is
    # that of one; the airplane, which has the two as parts of their own, counts each once
    nacelle = [((0, 0.02), 0.05), ((0.3, 0.08), 0.2), ((1.2, 0.1), 0.18), ((1.6, 0.02), 0.05)]
    for loft in ("straight", "smooth"):
        one, pair = (
            asb.Fuselage(xsecs=[asb.FuselageXSec(xyz_c=[x, 2, z], radius=r) for (x, z), r in nacelle], loft=loft,
                         symmetric=symmetric)
            for symmetric in (None, True)
        )  # fmt: skip
        placed = asb.Airplane(fuselages=[pair]).fuselages
        for measure in ("volume", "area_wetted", "area_projected", "area_base"):
            assert getattr(pair, measure)() == pytest.approx(sum(getattr(f, measure)() for f in placed)), measure
            assert getattr(pair, measure)() == pytest.approx(2 * getattr(one, measure)()), measure
        assert pair.fineness_ratio() == pytest.approx(one.fineness_ratio())
        assert pair.x_centroid_projected() == pytest.approx(one.x_centroid_projected())
        both = pair.mass_properties(density=1, areal_density=1)
        total = sum(f.mass_properties(density=1, areal_density=1) for f in placed)
        keys = ("mass", "x_cg", "y_cg", "z_cg", "Ixx", "Iyy", "Izz", "Ixy", "Iyz", "Ixz")
        assert [float(getattr(both, k)) for k in keys] == pytest.approx([float(getattr(total, k)) for k in keys])
        assert float(both.y_cg) == 0
        assert asb.Airplane(fuselages=[pair]).mass_properties(density=1).mass == pytest.approx(2 * one.volume())


@pytest.mark.parametrize(
    "width, height, shape, perimeter",
    [
        (2, 2, 2, 2 * np.pi),
        (3, 4, 1, 4 * 2.5),  # A diamond
        (3, 4, 1000, 14),  # A box
        (3, 0, 2, 6),
        (0, 4, 2, 8),
        (0, 0, 2, 0),
    ],
)
def test_perimeter_of_superellipses(width, height, shape, perimeter):
    """The formula in the code is a fit, within 0.1% of the exact perimeter. It also works on variables."""
    xsec = asb.FuselageXSec(width=width, height=height, shape=shape)
    assert xsec.xsec_perimeter() == pytest.approx(perimeter, rel=1e-3)

    x = cas.MX.sym("x", 3)
    xsec = asb.FuselageXSec(width=x[0], height=x[1], shape=x[2])
    function = cas.Function("f", [x], [xsec.xsec_perimeter()])
    assert float(function([width, height, shape])) == pytest.approx(perimeter, rel=1e-3)


def test_perimeter_is_smooth_where_width_and_height_are_equal():
    """Its slope is continuous there: half of the perimeter over the width, by symmetry."""
    h = 1e-7
    for shape in (1.5, 2, 3, 10):
        perimeter = [
            asb.FuselageXSec(width=width, height=0.3, shape=shape).xsec_perimeter()
            for width in (0.3 - h, 0.3, 0.3 + h)
        ]
        left, right = (
            (perimeter[1] - perimeter[0]) / h,
            (perimeter[2] - perimeter[1]) / h,
        )
        assert left == pytest.approx(right, rel=1e-5)
        assert left == pytest.approx(perimeter[1] / 2 / 0.3, rel=1e-5)


def test_points_on_the_surface():
    """An angle of 0 is on the right side, and 90 degrees at the top. The lines and meshes use the same axes."""
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[x, 1, 2], width=2, height=4, shape=4)
            for x in (0, 3)
        ]
    )
    points = np.stack(
        fuselage.xsecs[1].get_3D_coordinates(np.pi / 2 * np.arange(4)), axis=1
    )
    expected = np.array([[3, 2, 2], [3, 1, 4], [3, 0, 2], [3, 1, 0]])
    assert points == pytest.approx(expected, abs=1e-6)
    same_point = [
        np.array(fuselage.xsecs[1].get_3D_coordinates(np.radians(angle)))
        for angle in (-30, 330)
    ]
    assert same_point[0] == pytest.approx(same_point[1])
    x, y, z = fuselage.xsecs[1].get_3D_coordinates()
    assert np.abs(y - 1) ** 4 + np.abs((z - 2) / 2) ** 4 == pytest.approx(1)
    assert x == pytest.approx(3) and len(x) == 60

    right, top = (
        fuselage.mesh_line(y_nondim=1),
        fuselage.mesh_line(y_nondim=[0, 0], z_nondim=[-1, 1]),
    )
    assert np.stack(right) == pytest.approx(np.array([[0, 2, 2], [3, 2, 2]]))
    assert np.stack(top) == pytest.approx(np.array([[0, 1, 0], [3, 1, 4]]))
    for name in ("y_nondim", "z_nondim"):
        with pytest.raises(ValueError, match=name):
            fuselage.mesh_line(**{name: [1, 1, 1]})

    points, faces = fuselage.mesh_body(tangential_resolution=8)
    assert points.shape == (16, 3) and faces.shape == (8, 4)
    assert points[faces[0]] == pytest.approx(points[[0, 1, 9, 8]])
    corner = 0.5 ** (1 / 4)
    assert points[1] == pytest.approx([0, 1 + corner, 2 + 2 * corner])


def test_size_of_a_cross_section_is_given_once():
    for make in [
        lambda: asb.FuselageXSec(),
        lambda: asb.FuselageXSec(width=1),
        lambda: asb.FuselageXSec(radius=1, height=2),
    ]:
        with pytest.raises(ValueError, match="radius"):
            make()


def test_propulsor():
    """A disk with 60 points on its edge, and a cylinder that extends from there along the normal vector."""
    disk = asb.Propulsor(xyz_c=[1, 2, 3], radius=0.5)
    assert disk.xsec_area() == pytest.approx(np.pi / 4)
    assert disk.xsec_perimeter() == pytest.approx(np.pi)
    assert disk.volume() == 0
    x, y, z = disk.get_disk_3D_coordinates()
    assert x == pytest.approx(1) and y.shape == (60,)
    assert np.hypot(y - 2, z - 3) == pytest.approx(0.5)
    neighbors = np.hypot(np.diff(y), np.diff(z))
    assert neighbors == pytest.approx(2 * 0.5 * np.sind(3))  # Chords of 6 degrees

    cylinder = asb.Propulsor(
        xyz_c=[1, 2, 3], xyz_normal=[-2, 0, 0], radius=0.5, length=3
    )
    assert cylinder.volume() == pytest.approx(3 * np.pi / 4)
    x, y, z = cylinder.translate([1, 0, 0]).get_disk_3D_coordinates()
    assert x.shape == (60, 4)
    assert x[0] == pytest.approx([2, 1, 0, -1])
    assert np.hypot(y - 2, z - 3) == pytest.approx(0.5)
    assert cylinder.xyz_c == pytest.approx([1, 2, 3])  # Not changed


def test_symmetric_fuselage_has_a_mirror_image():
    """
    `symmetric=True` gives a fuselage a mirror image about the XZ plane, as for a wing (in AeroSandbox 4, it raised).
    """
    pod = asb.Fuselage(
        xsecs=[asb.FuselageXSec(xyz_c=[x, 2, 0], radius=0.1) for x in (0, 1)],
        symmetric=True,
    )
    left, right = asb.Airplane(fuselages=[pod]).fuselages
    assert [left.xsecs[0].xyz_c[1], right.xsecs[0].xyz_c[1]] == [2, -2]


def test_pending_deprecation_xyz_le_kwarg():
    """
    The pending-deprecation `xyz_le` argument (captured via **kwargs) should
    warn and translate the cross-sections, not be silently ignored.
    """
    with pytest.warns(DeprecationWarning, match="xyz_le.*until version 6"):
        fuselage = asb.Fuselage(
            xsecs=[asb.FuselageXSec(xyz_c=[0, 0, 0], radius=1)],
            xyz_le=[1, 2, 3],
        )
    assert np.allclose(fuselage.xsecs[0].xyz_c, [1, 2, 3])


def test_unrecognized_kwarg_raises():
    with pytest.raises(TypeError):
        asb.Fuselage(not_a_real_kwarg=42)


def test_fineness_ratio():
    """
    Builds an exact Sears-Haack body of known fineness ratio and checks
    Fuselage.fineness_ratio() against it. The fineness ratio is defined as
    length / max_diameter (not length / max_radius).
    """
    length = 10
    r_max = 0.7
    true_fineness_ratio = length / (2 * r_max)

    x = np.sinspace(0, length, 501)
    x_nondim = x / length
    r = r_max * (4 * x_nondim * (1 - x_nondim)) ** (3 / 4)  # Sears-Haack shape
    fuselage = asb.Fuselage(
        xsecs=[asb.FuselageXSec(xyz_c=[xi, 0, 0], radius=ri) for xi, ri in zip(x, r)]
    )

    assert fuselage.fineness_ratio(assumed_shape="sears-haack") == pytest.approx(
        true_fineness_ratio, rel=1e-3
    )
    ### Alternate spelling used by callers elsewhere in the codebase:
    assert fuselage.fineness_ratio(assumed_shape="sears_haack") == pytest.approx(
        true_fineness_ratio, rel=1e-3
    )
    ### The cylinder assumption should not depend on the radius distribution:
    cylinder = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[0, 0, 0], radius=r_max),
            asb.FuselageXSec(xyz_c=[length, 0, 0], radius=r_max),
        ]
    )
    assert cylinder.fineness_ratio(assumed_shape="cylinder") == pytest.approx(
        true_fineness_ratio
    )

    with pytest.raises(ValueError):
        fuselage.fineness_ratio(assumed_shape="not-a-shape")  # ty: ignore[invalid-argument-type]  # Not a shape, on purpose


def test_frames_are_orthonormal_in_every_direction():
    """
    The local axes of fuselage cross-sections and of propulsors are right-handed unit vectors, with
    the x-axis along the normal vector, also if that is vertical.
    """
    for normal in [
        [1, 0, 0],
        [-2, 0, 0],
        [1, 0, 1],
        [0.3, -0.5, 2],
        [0, 3, 0],
        [0, 0, 1],
        [0, 0, -1],
    ]:
        for frame in [
            asb.FuselageXSec(xyz_normal=normal, radius=1).compute_frame(),
            asb.Propulsor(xyz_normal=normal).compute_frame(),
        ]:
            frame = np.stack(frame, axis=0)
            assert np.allclose(frame @ frame.T, np.eye(3))
            assert np.linalg.det(frame) == pytest.approx(1)
            assert np.allclose(frame[0], np.array(normal) / np.linalg.norm(normal))
            assert frame[2, 2] >= 0  # z_local points up

    ### A rotor that points straight up has its full size
    disk = np.stack(
        asb.Propulsor(xyz_normal=[0, 0, 1], radius=0.3).get_disk_3D_coordinates()
    )
    assert np.allclose(np.linalg.norm(disk, axis=0), 0.3)
    assert np.allclose(disk[2], 0)


def test_arch():
    """
    A tube that rises, turns past vertical, and runs back has the same size as one that lies on its side. Before, its
    left side was joined to its right side at the top, which pinched it shut. An elbow has no such turn.
    """

    def make_tube(up, angles):
        directions = np.outer(np.cos(angles), [1, 0, 0]) + np.outer(np.sin(angles), up)
        centers = 2 * np.outer(np.sin(angles), [1, 0, 0])
        centers = centers - 2 * np.outer(np.cos(angles), up)
        return asb.Fuselage(
            xsecs=[
                asb.FuselageXSec(center, normal, width=0.4, height=0.4, shape=3)
                for center, normal in zip(centers, directions)
            ]
        )

    for angles in (np.linspace(0, np.pi, 8), np.array([0, np.pi / 2])):
        volumes = []
        for up in ([0, 0, 1], [0, 1, 0]):
            tube = make_tube(up, angles)
            volumes.append([tube.volume(), tube.mass_properties(density=1).mass])
        assert volumes[0] == pytest.approx(volumes[1])


def test_frame_with_symbolic_normal():
    """
    Tilts a cylinder of given size until its top is at a given height, from an initial guess that
    points straight up, and compares the gradient of its volume with finite differences.
    """

    def make_cylinder(tilt, radius):
        axis = np.array([np.sind(tilt), 0, np.cosd(tilt)])
        return asb.Fuselage(
            xsecs=[
                asb.FuselageXSec(xyz_c=0 * axis, xyz_normal=axis, radius=0.5),
                asb.FuselageXSec(xyz_c=2 * axis, xyz_normal=axis, radius=radius),
            ]
        )

    opti = asb.Opti()
    tilt = opti.variable(init_guess=30, lower=1, upper=80)
    radius = opti.variable(init_guess=1, lower=0.1)
    fuselage = make_cylinder(tilt, radius)
    opti.subject_to(fuselage.xsecs[1].xyz_c[2] == 1)
    opti.subject_to(fuselage.volume() == 2)
    opti.minimize(fuselage.area_wetted())
    sol = opti.solve(verbose=False)
    assert sol(tilt) == pytest.approx(60)
    assert sol(fuselage).volume() == pytest.approx(2)

    x = cas.MX.sym("x")
    for output in ["volume", "area_wetted"]:
        gradient = cas.Function(
            "gradient",
            [x],
            [cas.gradient(getattr(make_cylinder(40, x), output)(), x)],
        )
        finite_difference = (
            getattr(make_cylinder(40, 0.7 + 1e-5), output)()
            - getattr(make_cylinder(40, 0.7 - 1e-5), output)()
        ) / 2e-5
        assert float(gradient(0.7)) == pytest.approx(finite_difference, rel=1e-6)


def test_volume_with_changing_aspect_ratio():
    """
    A body that goes from a 1.2 x 1.2 circle to a 0.02 x 1.0 ellipse over 4 m. Width and height
    vary linearly, so the exact volume is pi/4 times the integral of w(x) * h(x), by Simpson's
    rule. (Before, the volume was 21% too low.)
    """
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[0, 0, 0], width=1.2, height=1.2),
            asb.FuselageXSec(xyz_c=[4, 0, 0.3], width=0.02, height=1.0),
        ]
    )
    volume = np.pi / 4 * 4 / 6 * (1.2 * 1.2 + 4 * 0.61 * 1.1 + 0.02 * 1.0)
    assert fuselage.volume() == pytest.approx(volume)
    assert fuselage.subdivide_sections(10).volume() == pytest.approx(volume)
    assert sum(fuselage.volume(per_section=True)) == pytest.approx(volume)

    ### The order of the cross-sections and the sign of their normal vectors do not matter
    backward = asb.Fuselage(xsecs=fuselage.xsecs[::-1])
    assert backward.volume() == pytest.approx(volume)


def test_cross_sectional_area_of_superellipses():
    """
    Compares with the exact formula, which has gamma functions, from hollow sides (`shape=0.7`) to a box.
    (Before, the error was up to 0.6%, and with the fit of 4.x, 0.02%.)
    """
    from scipy.special import gamma

    shape = np.concatenate([[0.7], np.linspace(1, 10, 100), [30, 100, 1000]])
    area = asb.FuselageXSec(width=2, height=3, shape=shape).xsec_area()
    exact = 6 * gamma(1 + 1 / shape) ** 2 / gamma(1 + 2 / shape)
    assert area == pytest.approx(exact, rel=1e-14)
    for shape, exact in [(1, 1 / 2), (2, np.pi / 4), (np.inf, 1)]:
        xsec = asb.FuselageXSec(width=1, height=1, shape=shape)
        assert xsec.xsec_area() == pytest.approx(exact, rel=1e-12)


def test_subdivide_sections_keeps_normals_and_color():
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[x, 0, x], xyz_normal=[2, 0, 2], radius=1)
            for x in (0, 1)
        ],
        color="red",
    )
    subdivided = fuselage.subdivide_sections(3)
    assert subdivided.color == "red"
    for xsec in subdivided.xsecs:
        assert np.allclose(xsec.compute_frame(), fuselage.xsecs[0].compute_frame())
    assert subdivided.volume() == pytest.approx(fuselage.volume())


def test_subdivide_sections_keeps_the_shape():
    """
    The surface between two cross-sections is ruled, also if they have different `shape`s. Before, these were
    interpolated, which gave 4% more volume here, and 17% more in extreme cases.
    """
    round_xsec = asb.FuselageXSec(radius=0.5)
    boxy_xsec = asb.FuselageXSec(xyz_c=[3, 0, 0], width=1, height=0.7, shape=8)
    ends = [asb.FuselageXSec(xyz_c=[x, 0, 0], radius=0) for x in (0, 3)]
    fuselage = asb.Fuselage(xsecs=[ends[0], round_xsec, boxy_xsec, ends[1]])

    volumes = []
    for fuse in (fuselage, fuselage.subdivide_sections(4)):
        points, faces = fuse.mesh_body(method="tri", tangential_resolution=80)
        a, b, c = (points[faces[:, i]] for i in range(3))
        volumes.append(np.sum(a * np.cross(b, c)) / 6)  # By the divergence theorem
    assert volumes[1] == pytest.approx(volumes[0], rel=0.005)
    ### The pointed end is a cone of the boxy shape
    assert fuselage.subdivide_sections(4).xsecs[10].shape == pytest.approx(8)


def _body_of_three_shapes() -> asb.Fuselage:
    """A body from a diamond-like section (1.5) to a boxy one (8), and to a point."""
    return asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[0, 0, 0], width=0.8, height=0.5, shape=1.5),
            asb.FuselageXSec(xyz_c=[2, 0, 0.3], width=1.2, height=0.9, shape=8),
            asb.FuselageXSec(xyz_c=[3, 0, 0.3], radius=0),
        ]
    )


def test_pieces_lie_on_the_straight_surface(tmp_path):
    """
    Between two shapes, the pieces of `subdivide_sections()` are the cross-sections of the straight surface, blends of
    the two superellipses: so cutting a body changes nothing. Before, each was a superellipse through its corners: 4.8e-3
    less volume here.
    """
    from scipy.integrate import quad

    fuselage = _body_of_three_shapes()
    pieces = fuselage.subdivide_sections(4)
    ### Toward the point at the end, whose shape is no part of the surface: superellipses of the body's shape, as before
    assert all(type(x) is asb.FuselageXSec and x.shape == 8 for x in pieces.xsecs[5:8])
    for zero in (onp.float64(0), onp.int64(0), onp.array(0.0)):  # Of any zero (before, those of NumPy made blends)
        point = _body_of_three_shapes()
        point.xsecs[-1].width = point.xsecs[-1].height = zero
        assert all(type(x) is asb.FuselageXSec and x.shape == 8 for x in point.subdivide_sections(4).xsecs[5:8])
    theta = np.linspace(0, 2 * np.pi, 361)
    a, b = (np.stack(x.get_3D_coordinates(theta), axis=1) for x in fuselage.xsecs[:2])
    for k, s in enumerate((0.25, 0.5, 0.75), start=1):
        piece = pieces.xsecs[k]
        assert np.stack(piece.get_3D_coordinates(theta), axis=1) == pytest.approx((1 - s) * a + s * b, abs=1e-14)
        ### Its area is that of its outline; its perimeter, the fit of its corner superellipse times the ratio of the
        ### outline's length to that superellipse's
        shapes, widths, heights = piece._terms()

        def outline(t, d, terms):  # Of the first quadrant; its derivative if d
            def f(x, shape):
                return x ** (2 / shape - d) * (2 / shape) ** d

            c, e = np.cos(t), np.sin(t)
            yy = sum(w_ / 2 * f(c, s_) for s_, w_, _ in zip(*terms)) * (-e if d else 1)
            zz = sum(h_ / 2 * f(e, s_) for s_, _, h_ in zip(*terms)) * (c if d else 1)
            return yy, zz

        def length(terms):
            return 4 * quad(lambda t: np.hypot(*outline(t, 1, terms)), 0, np.pi / 2, epsabs=0, epsrel=1e-10, limit=200)[0]

        terms = (shapes, widths, heights)
        area = 4 * quad(lambda t: outline(t, 0, terms)[0] * outline(t, 1, terms)[1], 0, np.pi / 2, epsabs=0, epsrel=1e-13)[0]
        corner = asb.FuselageXSec(width=piece.width, height=piece.height, shape=piece.shape)
        perimeter = corner.xsec_perimeter() * length(terms) / length(([piece.shape], [piece.width], [piece.height]))
        assert piece.xsec_area() == pytest.approx(area, rel=1e-13)
        assert piece.xsec_perimeter() == pytest.approx(perimeter, rel=1e-8)
        assert piece.equivalent_radius("perimeter") == pytest.approx(perimeter / (2 * np.pi), rel=1e-8)

    ### So the pieces have the volume of the whole, in each section, also when cut again
    for cut in (pieces, pieces.subdivide_sections(3)):
        assert cut.volume() == pytest.approx(fuselage.volume(), rel=1e-12)
    assert pieces.volume(per_section=True)[:4].sum() == pytest.approx(fuselage.volume(per_section=True)[0], rel=1e-12)
    half = asb.Fuselage(xsecs=pieces.xsecs[:3])  # Up to halfway between the first two
    assert half.subdivide_sections(2).volume() == pytest.approx(half.volume(), rel=1e-12)
    ### A piece whose shape is set is that superellipse: the one through its corners, as before
    piece = pieces.xsecs[2]
    assert "blend of 1.5 and 8" in repr(piece)
    ### Editing its width or height scales each of its superellipses' parts (x and z: of the height, as the axes tilt)
    edited = piece.copy()
    before = np.stack(edited.get_3D_coordinates(theta), axis=1) - edited.xyz_c
    edited.width, edited.height = 2 * edited.width, 0.5 * edited.height
    after = np.stack(edited.get_3D_coordinates(theta), axis=1) - edited.xyz_c
    assert after == pytest.approx(before * np.array([0.5, 2, 0.5]), abs=1e-14)
    fitted = pieces.copy()
    for xsec in fitted.xsecs:
        xsec.shape = xsec.shape
    assert all(xsec._blend is None for xsec in fitted.xsecs)
    assert fitted.volume() / fuselage.volume() - 1 == pytest.approx(-4.8e-3, abs=1e-4)
    ### A blend of more than two, and a blend in a smooth loft beside a part that curves, raise errors that say why
    third = asb.FuselageXSec(xyz_c=[4, 0, 0], radius=0.3, shape=3)
    with pytest.raises(ValueError, match="three or more superellipses"):
        asb.Fuselage(xsecs=[piece, third]).subdivide_sections(2)
    with pytest.raises(ValueError, match="blends two superellipses"):
        asb.Fuselage(xsecs=pieces.xsecs, loft="smooth").volume()
    ### Files and copies keep the blends
    pieces.save(tmp_path / "pieces.asb")
    for other in (asb.load(tmp_path / "pieces.asb"), pieces.copy()):
        assert other.xsecs[2]._blend == pytest.approx(piece._blend)
        assert other.volume() == pytest.approx(fuselage.volume(), rel=1e-14)
    ### An optimization of a size, and its solution
    opti = asb.Opti()
    width = opti.variable(init_guess=1.2, lower=0.5)
    xsecs = _body_of_three_shapes().xsecs
    xsecs[1].width = width
    pieces = asb.Fuselage(xsecs=xsecs).subdivide_sections(2)
    opti.subject_to(pieces.volume() >= 1.1 * fuselage.volume())
    opti.minimize(width)
    solved = opti.solve(verbose=False)(pieces)
    blend = solved.xsecs[1]._blend
    assert blend is not None and np.is_number(blend[2])
    assert solved.volume() == pytest.approx(1.1 * fuselage.volume(), rel=1e-8)
    assert solved.xsecs[1].xsec_area() == pytest.approx(solved.subdivide_sections(2).xsecs[2].xsec_area(), rel=1e-14)


def test_wetted_area_by_simpsons_rule():
    """
    Along each section, the perimeter is integrated by Simpson's rule, with the perimeter of the straight surface's
    outline halfway (a blend of the two superellipses, where the shapes differ): against the exact skin of
    `mass_properties(areal_density=1)`, before 3.9% and 20% more than it here, as the mean of the two perimeters is
    more than the perimeter of the outlines between them. (What is left is the slope of the skin, which the formula
    takes as one for each section.)
    """
    F = asb.FuselageXSec
    circle_to_ellipse = asb.Fuselage(xsecs=[F([0, 0, 0], radius=0.5), F([1, 0, 0], width=1.0, height=0.2)])
    different = asb.Fuselage(
        xsecs=[
            F([1.288, 0.163, 0.162], width=0.941, height=1.084, shape=3.741),
            F([2.347, -0.106, 0.039], width=0.788, height=0.919, shape=0.526),
            F([3.514, -0.002, -0.014], width=0.35, height=0.906, shape=0.671),
            F([4.69, 0.176, 0.097], width=0.505, height=0.888, shape=7.645),
        ]
    )
    for fuselage, error in ((circle_to_ellipse, 0.0213), (different, 0.1054)):
        skin = fuselage.mass_properties(areal_density=1.0).mass
        assert fuselage.area_wetted() / skin - 1 == pytest.approx(error, abs=5e-4)


def test_wetted_area_of_closed_forms():
    """
    Compares the wetted area with exact values: a sphere, and a cylinder and a box with flat ends.
    (Before, the ends and the slope of the skin were ignored: 0.784, 0.75, and 0.86 of the
    exact values.)
    """
    theta = np.linspace(0, np.pi, 41)
    sphere = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[-np.cos(t), 0, 0], radius=np.sin(t)) for t in theta
        ]
    )
    assert sphere.area_wetted() == pytest.approx(4 * np.pi, rel=2e-3)

    def with_flat_ends(**kwargs):
        return asb.Fuselage(
            xsecs=[
                asb.FuselageXSec(
                    xyz_c=[x, 0, 0], **{k: v * size for k, v in kwargs.items()}, shape=s
                )
                for x, size in [(0, 0), (0, 1), (3, 1), (3, 0)]
            ]
        )

    s = 2
    assert with_flat_ends(radius=1).area_wetted() == pytest.approx(
        2 * np.pi * 3 + 2 * np.pi, rel=2e-3
    )
    s = 1000
    assert with_flat_ends(width=1, height=2).area_wetted() == pytest.approx(
        6 * 3 + 2 * 2, rel=5e-3
    )


def make_cylinder(direction, radius=0.2, length=3, start=(2, 0, 1)):
    direction = np.array(direction) / np.linalg.norm(np.array(direction))
    return asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(
                xyz_c=np.array(start) + s * direction,
                xyz_normal=direction,
                radius=radius,
            )
            for s in np.linspace(0, length, 4)
        ]
    )


@pytest.mark.parametrize(
    "direction",
    [
        *[[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1], [1, 0, 1], [1, -2, 0]],
        *[[0, 1, 1], [0, 0.05, 1], [1, -2, 0.5]],
    ],
)
def test_length_and_projections_of_a_cylinder_in_any_direction(direction):
    """
    The projection of a cylinder is that of its side plus that of one of its ends. (Before, the length
    and the areas of a vertical pod were 0.)
    """
    fuselage = make_cylinder(direction)
    x, y, z = np.array(direction) / np.linalg.norm(np.array(direction))
    assert fuselage.length() == pytest.approx(3)
    for type, in_plane, normal in [
        ("XY", np.hypot(x, y), z),
        ("XZ", np.hypot(x, z), y),
    ]:
        assert fuselage.area_projected(type) == pytest.approx(
            2 * 0.2 * 3 * in_plane + np.pi * 0.2**2 * abs(normal), rel=1e-9
        )
        assert fuselage.x_centroid_projected(type) == pytest.approx(2 + 1.5 * x)


@pytest.mark.parametrize("direction", [[0, 1, 1], [0.2, 0.3, 1], [1, 1, 1]])
def test_projections_of_an_elliptic_cylinder(direction):
    """Against the convex hull of the projected points of its surface."""
    from scipy.spatial import ConvexHull

    fuselage = make_cylinder(direction)
    for xsec in fuselage.xsecs:
        xsec.width, xsec.height = 0.4, 0.6
    points = np.concatenate(
        [
            np.stack(xsec.get_3D_coordinates(np.linspace(0, 2 * np.pi, 361)), axis=1)
            for xsec in fuselage.xsecs
        ]
    )
    for type, axes in [("XY", [0, 1]), ("XZ", [0, 2])]:
        hull = ConvexHull(points[:, axes])
        assert fuselage.area_projected(type) == pytest.approx(hull.volume, rel=1e-3)


@pytest.mark.parametrize("library", ["opti", "torch", "jax"])
def test_projected_area_is_smooth_where_the_largest_end_switches(library, request):
    """
    Of a tilted fuselage, whose last cross-section grows past the first: the end that faces the plane is a smooth
    maximum of their projections, not the largest, which an optimizer would meet as a kink (Peter Sharpe's rule,
    2026-12-27). The slope is the same on both sides, and equals central differences in each library. (The maximum gave
    0.707 and 1.596.)
    """
    from aerosandbox.numpy._dispatch import gradient_of

    def area_projected(r):
        xsecs = make_cylinder([1, 0, 1]).xsecs
        last = xsecs[-1]
        xsecs[-1] = asb.FuselageXSec(xyz_c=last.xyz_c, xyz_normal=last.xyz_normal, radius=0.2 + r)
        return asb.Fuselage(xsecs=xsecs).area_projected()

    like = None
    if library == "torch":
        torch = pytest.importorskip("torch")
        like = torch.tensor(0.0, dtype=torch.float64)
    elif library == "jax":
        jax = pytest.importorskip("jax")
        request.getfixturevalue("jax_with_double_precision")
        like = jax.numpy.asarray(0.0)
    h = 1e-7
    slopes = []
    for r in (-1e-5, 0.0, 1e-5):
        difference = (area_projected(r + h) - area_projected(r - h)) / (2 * h)
        slope = float(np.get_value(gradient_of(area_projected, r, like=like)))
        assert slope == pytest.approx(difference, rel=1e-5)
        slopes.append(slope)
    assert slopes[0] == pytest.approx(slopes[2], rel=1e-2)


@pytest.mark.parametrize("library", ["opti", "torch", "jax"])
def test_pieces_between_shapes_have_derivatives(library, request):
    """
    The volume, mass, wetted area, perimeter and distance of the pieces between two shapes (which blend them), by their
    sizes and shapes: their derivatives equal central differences in each library, and so do their second derivatives
    those of the first (before, the perimeter's was infinite by a shape, so that an `Opti` of a variable shape stopped
    at its first iterate). Also where both neighbors of the pieces have a width of zero: there, the derivatives of the
    volume, mass and distance by either width equal one-sided differences (before, the pieces held the shares of the
    width, whose derivative was lost there).
    """
    from aerosandbox.numpy._dispatch import gradient_of

    points = onp.array([[1.0, 0.3, 0.2], [1.6, -0.1, 0.5], [0.4, 0.0, -0.1]])

    def pieces_of(r, width, second=False):
        xsecs = _body_of_three_shapes().xsecs
        xsecs[0].width, xsecs[0].shape, xsecs[1].shape = width + r, 1.5 + r, 8 - 3 * r
        if width == 0:  # Both zero at r = 0: r is that of the first, or of the second
            xsecs[0].width, xsecs[1].width = (0 * r, r) if second else (r, 0 * r)
        return asb.Fuselage(xsecs=xsecs).subdivide_sections(3)

    readers = [
        lambda f: f.volume(),
        lambda f: f.mass_properties(density=1.0, areal_density=0.3).Iyy,
        lambda f: f.mass_properties(density=1.0, areal_density=0.3).x_cg,
        lambda f: f.area_wetted(),
        lambda f: f.xsecs[1].xsec_perimeter(),
        lambda f: np.sum(f.signed_distance(points) * onp.array([1.0, -2.0, 0.5])),
    ]
    like = None
    if library == "torch":
        torch = pytest.importorskip("torch")
        like = torch.tensor(0.0, dtype=torch.float64)
    elif library == "jax":
        jax = pytest.importorskip("jax")
        request.getfixturevalue("jax_with_double_precision")
        like = jax.numpy.asarray(0.0)

    def value(x):
        return float(np.get_value(x))

    ### (Not of the perimeter, whose line has a kink where it opens, nor of the distance of a point on the sheet)
    opening = [*readers[:3], lambda f: np.sum(f.signed_distance(points[:2]) * onp.array([1.0, -2.0]))]
    if library == "jax":  # Eager JAX compiles each operation (70 s for all): the volume and the distance only, as the
        readers, opening = [readers[0], readers[-1]], [opening[0], opening[-1]]  # others run the same formulas in all libraries
    h, k = 1e-6, 1e-4
    for reader in readers:
        def f(r):
            return reader(pieces_of(r, 0.8))

        def first(r):
            return gradient_of(f, r, like=like)

        assert value(first(0.1)) == pytest.approx((f(0.1 + h) - f(0.1 - h)) / (2 * h), rel=1e-6, abs=1e-9)
        second = value(gradient_of(first, 0.1, like=like))
        assert second == pytest.approx((value(first(0.1 + k)) - value(first(0.1 - k))) / (2 * k), rel=1e-5, abs=1e-6)

    ### By the second width, the volume and the distance (before, 1.02899 for the volume's 1.03310: the pieces toward the
    ### point took a shape from shares of 0 / 0). (Not the skin's moments: there, the skin of the whole opens from a line)
    for second, reader in [*((False, r) for r in opening), (True, opening[0]), (True, opening[-1])]:
        def g(r):
            return reader(pieces_of(r, 0.0, second))

        assert value(gradient_of(g, 0.0, like=like)) == pytest.approx((g(h) - g(0.0)) / h, rel=1e-5, abs=1e-6)


def test_projected_area_is_smooth_where_a_fuselage_turns_through_the_plane():
    """
    Of a cylinder whose axis tilts through the XY plane: in an optimization, the side each end faces is that of the
    initial guess, held, so that the projected area has one slope at zero tilt (the |sin| gave -0.0022 and 0.0022 per
    degree), and the `Opti` warns if the solution tilts the other way.
    """

    def area_projected(tilt):
        direction = np.stack([np.cosd(tilt), 0 * tilt, np.sind(tilt)])
        xsecs = [asb.FuselageXSec(xyz_c=np.array([2.0, 0, 1]) + s * direction, xyz_normal=direction, radius=0.2) for s in (0, 3)]
        return asb.Fuselage(xsecs=xsecs).area_projected("XY")

    opti = asb.Opti()
    tilt = opti.parameter(0)
    area = area_projected(tilt)

    def at(value):
        opti.set_value(tilt, value)
        return opti.value(area)

    h = 1e-6
    assert (at(h) - at(0)) / h == pytest.approx((at(0) - at(-h)) / h, rel=1e-6)
    assert (at(h) - at(0)) / h == pytest.approx((area_projected(h) - area_projected(0)) / h, rel=1e-6)

    opti = asb.Opti()
    tilt = opti.variable(init_guess=5)
    opti.subject_to(tilt == -5)
    area = area_projected(tilt)
    with pytest.warns(UserWarning, match="face the plane XY"):
        opti.solve(verbose=False)


def test_projected_area_of_a_cone():
    """From the front or from the back, with the centroid at 2/3 of the length."""
    xsecs = [asb.FuselageXSec(xyz_c=[x, 0, 0], radius=x / 10) for x in (0, 3)]
    for fuselage in [asb.Fuselage(xsecs=xsecs), asb.Fuselage(xsecs=xsecs[::-1])]:
        assert fuselage.area_projected() == pytest.approx(0.9)
        assert fuselage.x_centroid_projected() == pytest.approx(2)


def test_AeroBuildup_of_a_duct():
    """A body that folds back gave NaN if its ends are at the same place, and a CD of 1e8 if they are 1 cm apart."""
    duct = asb.Fuselage(
        name="Nacelle",
        xsecs=[
            asb.FuselageXSec([x, 0, 0], radius=radius)
            for x, radius in [(3, 0.7), (0, 0.75), (0.1, 0.9), (3.01, 0.72)]
        ],
    )
    op_point = asb.OperatingPoint(velocity=60)
    with pytest.raises(ValueError, match="'Nacelle' folds back on itself"):
        asb.AeroBuildup(asb.Airplane(fuselages=[duct]), op_point).run()
    duct.xsecs = duct.xsecs[1:]
    asb.AeroBuildup(asb.Airplane(fuselages=[duct]), op_point).run()


def test_AeroBuildup_of_a_vertical_pod():
    """
    A vertical pod in the wind has the drag of a cylinder across the flow. Before, this drag was NaN.
    The same pod has the same drag, and opposite pitching moments, if it points up or down.
    """
    up, down = [
        asb.AeroBuildup(
            asb.Airplane(fuselages=[make_cylinder(d, start=(0, 0, 0))]),
            asb.OperatingPoint(velocity=30),
        ).run()
        for d in ([0, 0, 1], [0, 0, -1])
    ]
    CD_of_side = up["D"] / asb.OperatingPoint(velocity=30).dynamic_pressure() / 1.2
    assert 0.2 < CD_of_side < 1.2
    assert up["D"] == pytest.approx(down["D"])
    assert up["M_b"][1] == pytest.approx(-down["M_b"][1])


@pytest.mark.parametrize("seed", range(5))
def test_volume_and_wetted_area_match_mesh(seed):
    """
    Compares random bodies, with tilted, offset, and non-round cross-sections of equal shape, with
    their meshes. The volume is exact (the mesh's polygons lack some of the area). The wetted area is an
    approximation.
    """
    trimesh = pytest.importorskip("trimesh")
    rng = np.random.default_rng(seed)
    shape = [1.5, 2, 3, 5, 8][seed]

    def random_xsec(x, size):
        return dict(
            xyz_c=[x, *rng.uniform(-0.2, 0.2, 2)],
            xyz_normal=[1, *rng.uniform(-0.2, 0.2, 2)],
            width=size * rng.uniform(0.5, 1),
            height=size * rng.uniform(0.5, 1),
            shape=shape,
        )

    nose, middle, tail = [
        random_xsec(x, size) for x, size in [(0, 0.5), (1, 1), (3, 0.5)]
    ]
    ### Close the ends
    zero = dict(width=0, height=0)
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(**kwargs)
            for kwargs in [nose | zero, nose, middle, tail, tail | zero]
        ]
    )
    points, faces = fuselage.mesh_body(method="tri", tangential_resolution=200)
    mesh = trimesh.Trimesh(points, faces)
    assert fuselage.volume() == pytest.approx(mesh.volume, rel=0.01)
    assert fuselage.area_wetted() == pytest.approx(mesh.area, rel=0.03)


def test_smooth_loft_of_an_ellipsoid():
    """
    Through 7 sections of an ellipsoid of revolution, a smooth loft has a volume 12 times closer to the ellipsoid's
    than a straight one, and a wetted area 7 times closer. They are the curve's: its pieces converge on them. The analyses see the
    pieces, also of a mirror image on a turned frame.
    """
    from scipy.integrate import quad

    a, b = 2.0, 0.4
    x = np.array([-1.9, -1.4, -0.7, 0, 0.7, 1.4, 1.9])

    def ellipsoid(loft):
        return asb.Fuselage(
            loft=loft,
            xsecs=[
                asb.FuselageXSec(xyz_c=[xi, 0.0, 0.0], radius=b * (1 - (xi / a) ** 2) ** 0.5)
                for xi in x
            ],
        )

    smooth, straight = ellipsoid("smooth"), ellipsoid("straight")
    volume = np.pi * b**2 * (x[-1] - x[0] - (x[-1] ** 3 - x[0] ** 3) / (3 * a**2))
    radius = lambda x: b * (1 - (x / a) ** 2) ** 0.5
    area = quad(
        lambda x: 2 * np.pi * radius(x) * (1 + (b**2 * x / a**2 / radius(x)) ** 2) ** 0.5,
        x[0],
        x[-1],
    )[0]
    for method, exact, ratio in (("volume", volume, 12), ("area_wetted", area, 6)):
        error = getattr(smooth, method)() - exact
        assert abs(error) < abs(getattr(straight, method)() - exact) / ratio, method
        errors = [
            abs(getattr(smooth.subdivide_sections(k), method)() - exact - error)
            for k in (8, 16)
        ]
        assert errors[0] / errors[1] == pytest.approx(4, rel=0.1), method
    # The curve has a fixed normal and shape, so its volume is exact: the limit of the pieces' (by Richardson)
    fine, finer = (smooth.subdivide_sections(k).volume() for k in (64, 128))
    assert smooth.volume() == pytest.approx((4 * finer - fine) / 3, rel=1e-10)

    moved = ellipsoid("smooth")
    moved.symmetric = True
    moved.frame = asb.Frame(xyz=[0, 2, 0], axis="z", angle_deg=10)
    right, left = asb.Airplane(parts=[moved]).fuselages
    assert len(right.xsecs) == 25 and right.volume() == pytest.approx(smooth.volume())
    assert left.xsecs[3].xyz_c == pytest.approx(right.xsecs[3].xyz_c * [1, -1, 1])
    # Its signed distance is the curve's, also on the placed pieces
    assert smooth.signed_distance([0, 0, 0]) == pytest.approx(-radius(0), abs=1e-3)
    assert right.signed_distance([0, 2, 0]) == pytest.approx(smooth.signed_distance([0, 0, 0]), abs=1e-12)


def test_volume_and_mass_of_a_smooth_loft_are_those_of_the_curved_surface():
    """
    A smooth fuselage's `volume()` is `mass_properties(density=1).mass`, and of elliptic cross-sections, both are the
    volume of its curved surface, as `signed_distance()` defines it (an independent integral: its cross-sections at 64
    and 128 steps of each section, joined by straight pieces, extrapolated, with their polygons' area made the
    ellipses'). So are the center of gravity and the inertia, within the 5e-5 by which these polygons of 360 points
    lack the ellipses' area (`test_fuselage_exact_moments.py` checks them to rounding). (Before, the mass was 7e-3
    less: that of the pieces.)
    """
    import numpy as onp

    from aerosandbox.geometry.test_geometry.test_wing import _curved_cross_sections
    from aerosandbox.weights.mass_properties_of_shapes import _mass_properties_of_loft

    def section(xyz, width, height):
        return asb.FuselageXSec(xyz_c=xyz, width=width, height=height, xyz_up=[0, 0.3, 1])

    fuselage = asb.Fuselage(
        loft="smooth",
        xsecs=[
            section([0, 0, 0], 0.05, 0.06),
            section([0.3, 0, 0.05], 0.3, 0.35),
            section([1.2, 0.1, 0.15], 0.4, 0.5),
            section([2.2, 0.2, 0.5], 0.2, 0.25),
            section([2.6, 0.2, 0.8], 0.05, 0.05),
        ],
    )
    theta = onp.linspace(0, 2 * np.pi, 361)[:-1] + 1e-9  # Polygons of 360 points, as `mass_properties()` had
    polygon = onp.stack([onp.cos(theta), onp.sin(theta)], axis=1)
    area = onp.sum(polygon[:, 0] * onp.roll(polygon[:, 1], -1) - polygon[:, 1] * onp.roll(polygon[:, 0], -1)) / 2
    mass = fuselage.mass_properties(density=1)
    assert fuselage.volume() == pytest.approx(mass.mass, rel=1e-14)
    found = []
    for n in (64, 128):
        points = _curved_cross_sections(fuselage, n, lambda share, slots, i: polygon)
        props = _mass_properties_of_loft(list(points.transpose(1, 0, 2)), list(points[0]), 1.0, 0, 0, "")
        found.append(onp.array([props.mass, props.x_cg, props.z_cg, props.Ixx, props.Iyy, props.Izz, props.Ixz]))
    exact = (4 * found[1] - found[0]) / 3
    assert fuselage.volume() == pytest.approx(exact[0] * np.pi / area, rel=1e-9)
    assert [mass.x_cg, mass.z_cg, mass.Ixx, mass.Iyy, mass.Izz, mass.Ixz] == pytest.approx(exact[1:], rel=1e-4)
    assert abs(fuselage.subdivide_sections(4).volume() / fuselage.volume() - 1) > 1e-3  # Not that of the pieces


def test_smooth_loft_of_a_jump_in_shape():
    """Where the shape jumps from 2 to 20, it goes between them by a smooth step, C1 and never beyond them, in the
    pieces, the volume and the distance alike (the Hermite curve dipped to -0.25 next to the jump)."""
    import numpy as onp

    fuselage = asb.Fuselage(
        loft="smooth",
        xsecs=[asb.FuselageXSec(xyz_c=[x, 0, 0], radius=0.3, shape=s) for x, s in ((0, 2), (1, 2), (2, 20), (3, 20))],
    )
    pieces = fuselage.subdivide_sections(16)
    shapes = onp.array([xsec.shape for xsec in pieces.xsecs])
    assert onp.all((shapes >= 2) & (shapes <= 20))
    assert onp.all(onp.diff(shapes) >= 0)  # Monotone, as the sections' shapes are
    assert fuselage.volume() == pytest.approx(pieces.volume(), rel=1e-3)
    points = onp.random.default_rng(0).uniform([-0.1, -0.4, -0.4], [3.1, 0.4, 0.4], (200, 3))
    d = fuselage.signed_distance(points)
    gaps = [onp.abs(d - fuselage.subdivide_sections(k).signed_distance(points)).max() for k in (16, 32)]
    assert gaps[1] < 1e-3 and gaps[1] < gaps[0] / 3  # Converging, as 1 / K^2


def test_smooth_loft_behind_a_flat_nose(jax_with_double_precision):
    """A flat nose, 1 mm long or none: the curve stays within the sizes nearby, the same in every library."""
    jax = jax_with_double_precision

    def body(cap, length=2.0):
        return asb.Fuselage(
            loft="smooth",
            xsecs=[
                asb.FuselageXSec(xyz_c=np.array([x, 0.0, 0.0]) * length, radius=r)
                for x, r in ((0, 0), (cap, 0.3), (0.3, 0.36), (0.6, 0.33), (1, 0.15))
            ],
        )

    for cap in (0.0, 1e-3):
        widths = [x.width for x in body(cap).subdivide_sections(8).xsecs]
        assert max(widths) < 0.73 and min(widths) >= 0, cap
        assert body(cap).volume() == pytest.approx(0.61, rel=0.01), cap
    # The same where the length of the nose is not known in advance
    volume = body(0.0).volume()
    assert jax.jit(lambda length: body(0.0, length).volume())(2.0) == pytest.approx(volume, rel=1e-12)
    opti = asb.Opti()
    length = opti.variable(init_guess=2.0)
    opti.subject_to(length == 2.0)
    assert opti.solve(verbose=False)(body(0.0, length).volume()) == pytest.approx(volume, rel=1e-12)
