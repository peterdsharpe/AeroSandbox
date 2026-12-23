import aerosandbox as asb
import aerosandbox.numpy as np
import pytest


def make_fuselage() -> asb.Fuselage:
    return asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[0, 0, 0], radius=0),
            asb.FuselageXSec(xyz_c=[0.5, 0, 0], radius=0.5),
            asb.FuselageXSec(xyz_c=[1, 0, 0], radius=0.3),
        ]
    )


def test_init():
    fuselage = make_fuselage()
    assert len(fuselage.xsecs) == 3
    assert fuselage.length() == pytest.approx(1.0)


def test_deprecated_symmetric_kwarg_raises():
    """
    The deprecated `symmetric` argument (captured via **kwargs) should raise,
    not be silently ignored.
    """
    with pytest.raises(DeprecationWarning):
        asb.Fuselage(symmetric=True)


def test_pending_deprecation_xyz_le_kwarg():
    """
    The pending-deprecation `xyz_le` argument (captured via **kwargs) should
    warn and translate the cross-sections, not be silently ignored.
    """
    with pytest.warns(match="xyz_le"):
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
    r_max = 1.0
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
        fuselage.fineness_ratio(assumed_shape="not-a-shape")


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
    tilt = opti.variable(init_guess=30, lower_bound=1, upper_bound=80)
    radius = opti.variable(init_guess=1, lower_bound=0.1)
    fuselage = make_cylinder(tilt, radius)
    opti.subject_to(fuselage.xsecs[1].xyz_c[2] == 1)
    opti.subject_to(fuselage.volume() == 2)
    opti.minimize(fuselage.area_wetted())
    sol = opti.solve(verbose=False)
    assert sol(tilt) == pytest.approx(60)
    assert sol(fuselage).volume() == pytest.approx(2)

    import casadi as cas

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
    assert sum(fuselage.volume(_sectional=True)) == pytest.approx(volume)

    ### The order of the cross-sections and the sign of their normal vectors do not matter
    backward = asb.Fuselage(xsecs=fuselage.xsecs[::-1])
    assert backward.volume() == pytest.approx(volume)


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


@pytest.mark.parametrize("seed", range(5))
def test_volume_and_wetted_area_match_mesh(seed):
    """
    Compares random bodies, with tilted, offset, and non-round cross-sections of equal shape, with
    their meshes. The volume is exact, except for the area of the cross-sections themselves (within
    0.6%, see `FuselageXSec.xsec_area()`). The wetted area is an approximation.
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
    assert fuselage.volume() == pytest.approx(abs(mesh.volume), rel=0.01)
    assert fuselage.area_wetted() == pytest.approx(mesh.area, rel=0.03)


if __name__ == "__main__":
    pytest.main()
