from aerosandbox import Wing, WingXSec, Airfoil, ControlSurface
import aerosandbox.numpy as np
import pytest


def w() -> Wing:
    wing = Wing(
        name="MyWing",
        xsecs=[
            WingXSec(
                xyz_le=np.array([1, 1, 0]),
                chord=0.5,
                twist=5,
                airfoil=Airfoil("mh60"),
                control_surfaces=[
                    ControlSurface(
                        symmetric=True,
                    )
                ],
            ),
            WingXSec(
                xyz_le=np.array([2, 2, 0]),
                chord=0.5,
                twist=5,
                airfoil=Airfoil("mh60"),
                control_surfaces=[ControlSurface(symmetric=True)],
            ),
        ],
        symmetric=True,
    ).translate(np.array([1, 2, 3]))
    return wing


def test_span():
    assert w().span() == pytest.approx(2)


def test_area():
    assert w().area() == pytest.approx(1)


def test_aspect_ratio():
    assert w().aspect_ratio() == pytest.approx(4)


def test_is_entirely_symmetric():
    assert w().is_entirely_symmetric()


def test_mean_geometric_chord():
    assert w().mean_geometric_chord() == pytest.approx(0.5)


def test_mean_aerodynamic_chord():
    assert w().mean_aerodynamic_chord() == pytest.approx(0.5)


def test_mean_twist_angle():
    assert w().mean_twist_angle() == pytest.approx(5)


def test_mean_sweep_angle():
    assert w().mean_sweep_angle() == pytest.approx(45)


def test_aerodynamic_center():
    ac = w().aerodynamic_center()

    assert ac[0] == pytest.approx(1 + 1.5 + 1 / 8, abs=2e-2)
    assert ac[1] == pytest.approx(0)
    assert ac[2] == pytest.approx(3, abs=2e-2)


def test_mesh_line_with_iterable_x_nondim():
    """
    mesh_line() should accept an iterable x_nondim (one value per xsec) with
    add_camber=True; each xsec's camber must be evaluated at that xsec's own
    x_nondim value. Previously, this raised a broadcast ValueError (or gave
    wrong points) because the full x_nondim iterable was passed to
    local_camber().
    """
    wing = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=1.0, airfoil=Airfoil("naca4412")),
            WingXSec(xyz_le=[0, 1, 0], chord=0.8, airfoil=Airfoil("naca4412")),
            WingXSec(xyz_le=[0.1, 2, 0], chord=0.5, airfoil=Airfoil("naca4412")),
            WingXSec(xyz_le=[0.2, 3, 0], chord=0.3, airfoil=Airfoil("naca4412")),
        ]
    )

    x_nondims = [0.25, 0.3, 0.35, 0.4]
    points = wing.mesh_line(x_nondim=x_nondims, add_camber=True)

    assert len(points) == len(wing.xsecs)

    ### Each point should match the scalar-input result at that cross-section:
    for i, x_nondim in enumerate(x_nondims):
        points_scalar = wing.mesh_line(x_nondim=x_nondim, add_camber=True)
        assert np.allclose(points[i], points_scalar[i])

    ### Wrong-length iterables should be rejected:
    with pytest.raises(ValueError):
        wing.mesh_line(x_nondim=[0.25, 0.3], add_camber=True)


def test_aerodynamic_center_with_symbolic_geometry():
    """Wing.aerodynamic_center() should work when the geometry itself is made of
    optimization variables (regression test: the twist-axis validity check used
    a numeric branch, which raised 'Can only determine truth value of a numeric
    MX' for symbolic spans)."""
    import aerosandbox as asb

    opti = asb.Opti()
    half_span = opti.variable(init_guess=3, lower_bound=1)
    wing = asb.Wing(
        xsecs=[
            asb.WingXSec(
                xyz_le=[0, 0, 0], chord=1, twist=2, airfoil=asb.Airfoil("naca0012")
            ),
            asb.WingXSec(
                xyz_le=[0.2, half_span, 0.2],
                chord=0.6,
                twist=0,
                airfoil=asb.Airfoil("naca0012"),
            ),
        ],
        symmetric=True,
    )

    ac = wing.aerodynamic_center()  # should not raise
    opti.minimize(ac[0])
    sol = opti.solve(verbose=False)

    assert np.all(np.isfinite(sol(ac)))


def test_mesh_body_faces_point_outward():
    """
    All faces of the mesh of a wing point outward, so that the volume that it encloses is that of
    the wing. (Before, the tip, the trailing edge, and the mirrored half were
    inside out, so symmetric wings enclosed a volume of zero.)
    """
    trimesh = pytest.importorskip("trimesh")

    for symmetric in [False, True]:
        for method in ["tri", "quad"]:
            wing = Wing(
                xsecs=[
                    WingXSec(xyz_le=[0, 0.1, 0], chord=1, airfoil=Airfoil("naca4412")),
                    WingXSec(
                        xyz_le=[0.2, 3, 0.2],
                        chord=0.6,
                        twist=3,
                        airfoil=Airfoil("naca0012"),
                    ),
                ],
                symmetric=symmetric,
            )
            mesh = trimesh.Trimesh(*wing.mesh_body(method=method))
            assert mesh.is_winding_consistent
            assert mesh.volume == pytest.approx(wing.volume(), rel=0.01)


def make_simple_wing(*xsecs, **kwargs) -> Wing:
    """Creates a NACA 0012 wing from (xyz_le, chord) tuples."""
    return Wing(
        xsecs=[
            WingXSec(xyz_le=xyz_le, chord=chord, airfoil=Airfoil("naca0012"))
            for xyz_le, chord in xsecs
        ],
        **kwargs,
    )


def test_centerline_distance_only_applies_to_symmetric_wings():
    """
    A wing that is given from tip to tip, without a cross-section at the center, has no
    fictitious center section. (Before, its reference span was 9 instead of 6.)
    """
    import aerosandbox as asb

    wing = make_simple_wing(([0, -3, 0], 1), ([0, 3, 0], 1))
    assert wing.span(include_centerline_distance=True) == pytest.approx(6)
    assert wing.area(include_centerline_distance=True) == pytest.approx(6)
    assert wing.aspect_ratio("effective") == pytest.approx(6)
    assert asb.Airplane(wings=[wing]).b_ref == pytest.approx(6)

    ### Symmetric wings are not affected:
    wing = make_simple_wing(([0, 1, 0], 1), ([0, 3, 0], 1), symmetric=True)
    assert wing.span(include_centerline_distance=True) == pytest.approx(6)
    assert wing.area(include_centerline_distance=True) == pytest.approx(6)


def test_projected_spans_and_areas_are_positive():
    """
    Projected spans and areas do not depend on the direction in which a wing is given, and the
    two sides of a V-shaped wing add up instead of canceling.
    """
    for y, z in [(2, 1), (-2, 1), (2, -1), (-2, -1)]:
        wing = make_simple_wing(([0, 0, 0], 1), ([1, y, z], 1))
        assert wing.span("y") == pytest.approx(2)
        assert wing.span("z") == pytest.approx(1)
        assert wing.area("xy") == pytest.approx(2)
        assert wing.area("xz") == pytest.approx(1)

    v_wing = make_simple_wing(([0, -2, 1], 1), ([0, 0, 0], 1), ([0, 2, 1], 1))
    assert v_wing.area("xz") == pytest.approx(2)


def test_wing_with_two_pointed_tips():
    """
    A diamond-shaped wing, given from tip to tip. For each triangular half, the mean aerodynamic
    chord is 2/3 of the root chord, and the aerodynamic center is at a quarter of it.
    (Before, the chord of zero at the first cross-section raised a ZeroDivisionError.)
    """
    wing = make_simple_wing(([0.5, -1, 0], 0), ([0, 0, 0], 1), ([0.5, 1, 0], 0))
    assert wing.area() == pytest.approx(1)
    assert wing.mean_aerodynamic_chord() == pytest.approx(2 / 3)
    # The leading edge of the mean aerodynamic chord is at y = 1/3, x = 1/6.
    assert np.allclose(wing.aerodynamic_center(), [1 / 6 + 0.25 * 2 / 3, 0, 0])


def test_wing_with_a_step_in_chord():
    """
    Two cross-sections at the same place make a step in the chord. (Before, the area, span, and
    all forces were NaN.)
    """
    import aerosandbox as asb

    wing = make_simple_wing(
        ([0, 0, 0], 1), ([0, 2, 0], 1), ([0.25, 2, 0], 0.5), ([0.25, 4, 0], 0.5)
    )
    assert wing.area() == pytest.approx(3)
    assert wing.span() == pytest.approx(4)
    assert wing.mean_aerodynamic_chord() == pytest.approx((2 * 1 + 1 * 0.5) / 3)
    assert np.allclose(
        wing.aerodynamic_center(), [(2 * 0.25 + 1 * 0.375) / 3, 5 / 3, 0]
    )

    ### The forces are close to those of a wing that changes its chord over 5% of its span
    ### instead of at once.
    smooth_wing = make_simple_wing(
        ([0, 0, 0], 1), ([0, 1.9, 0], 1), ([0.25, 2.1, 0], 0.5), ([0.25, 4, 0], 0.5)
    )
    op_point = asb.OperatingPoint(velocity=20, alpha=5)
    for analysis in [asb.AeroBuildup, asb.VortexLatticeMethod, asb.LiftingLine]:
        CL, CL_smooth = [
            analysis(asb.Airplane(wings=[w]), op_point).run()["CL"]
            for w in (wing, smooth_wing)
        ]
        assert np.all(CL == pytest.approx(CL_smooth, rel=0.03))


def test_translated_wing_has_its_own_control_surfaces():
    """
    Deflecting the control surfaces of a translated copy does not deflect those of the original.
    """
    wing = make_simple_wing(([0, 0, 0], 1), ([0, 1, 0], 1), color="red")
    wing.xsecs[0].control_surfaces = [ControlSurface(name="flap")]
    copy_of_wing = wing.translate([1, 0, 0])
    copy_of_wing.set_control_surface_deflections({"flap": 10})
    assert wing.xsecs[0].control_surfaces[0].deflection == 0
    assert copy_of_wing.xsecs[0].control_surfaces[0].deflection == 10
    assert wing.subdivide_sections(2).color == "red"


def test_deflected_shape():
    """
    The shape for drawings and exports has its control surfaces deflected. Its trailing edge is
    where a rotation of the undeflected one about the hinge puts it: down for a positive
    deflection, and opposite on the left side for an aileron.
    """
    wing = make_simple_wing(
        ([0, 0, 0], 2), ([0, 1, 0], 2), ([0, 2, 0], 2), symmetric=True
    )
    wing.xsecs[1].control_surfaces = [
        ControlSurface(name="aileron", hinge_point=0.7, symmetric=False)
    ]
    assert wing._with_deflected_shape()[0] is wing  # Nothing is deflected

    points, _ = wing.mesh_body()
    thin_points, _ = wing.mesh_thin_surface()
    wing.set_control_surface_deflections({"aileron": 10})
    right, left = wing._with_deflected_shape()

    ### The meshes of the wing itself, which analyses use, do not change
    assert np.all(wing.mesh_body()[0] == points)
    assert np.all(wing.mesh_thin_surface()[0] == thin_points)

    def get_trailing_edge(half: Wing) -> np.ndarray:
        return np.array(half.mesh_line(x_nondim=1, z_nondim=0))

    ### Rotate the trailing edge (x/c = 1) about the hinge, which is on the lower surface
    half_thickness = Airfoil("naca0012").local_thickness(0.7) / 2
    x = 2 * (0.7 + 0.3 * np.cosd(10) + half_thickness * np.sind(10))
    z = 2 * (-0.3 * np.sind(10) + half_thickness * (np.cosd(10) - 1))

    expected = np.array([[2, 0, 0], [2, 1, 0], [x, 1, z], [x, 2, z]])
    assert np.allclose(get_trailing_edge(right), expected, atol=1e-3)
    expected = expected[::-1] * np.array([1, -1, -1])
    assert np.allclose(get_trailing_edge(left), expected, atol=1e-3)

    ### The leading edge stays, and there is a flap instead if the deflection is symmetric
    assert np.allclose([xsec.xyz_le[0] for xsec in right.xsecs], 0)
    wing.xsecs[1].control_surfaces[0].symmetric = True
    (flapped,) = wing._with_deflected_shape()
    assert flapped.symmetric
    assert np.allclose(get_trailing_edge(flapped), get_trailing_edge(right))


def test_mesh_of_a_wing_cut_from_sheet():
    """
    A tail cut from a 6 mm sheet, with a tapered chord, so that its airfoils differ. Its volume is that
    of a trapezoidal plate. (Before, the mesh had 7.4 times this volume.)
    """

    def sheet(t):
        return Airfoil(
            "sheet", np.array([[1, t / 2], [0, t / 2], [0, -t / 2], [1, -t / 2]])
        )

    wing = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, y, 0], chord=c, airfoil=sheet(0.006 / c))
            for y, c in [(0, 0.2), (0.3, 0.1)]
        ]
    )
    points, faces = wing.mesh_body(method="tri")
    a, b, c = (points[faces[:, i]] for i in range(3))
    volume = np.sum(a * np.cross(b, c)) / 6  # By the divergence theorem
    assert abs(volume) == pytest.approx(0.006 * 0.15 * 0.3, rel=0.01)


def test_subdivided_wing_keeps_its_shape():
    """
    The surface between two cross-sections is ruled: its leading and trailing edges are straight, also
    if the section has both taper and twist. AVL 3.40 gives CL = 0.691 for this wing at 2 degrees (with
    a lift slope factor of 1). Before, the twist angle was linear, and the vortex-lattice method gave
    0.502.
    """
    wing = Wing(
        symmetric=True,
        xsecs=[
            WingXSec(xyz_le=[0, y, 0], chord=c, twist=t, airfoil=Airfoil("naca0012"))
            for y, c, t in [(0, 2, 8), (5, 0.4, -2)]
        ],
    )
    subdivided = wing.subdivide_sections(4)
    trailing_edge = np.stack(subdivided.mesh_line(x_nondim=1), axis=0)
    assert np.allclose(np.diff(trailing_edge, 2, axis=0), 0)
    assert subdivided.xsecs[4].chord == 0.4
    assert subdivided.xsecs[4].twist == -2

    import aerosandbox as asb

    aero = asb.VortexLatticeMethod(
        asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=50, alpha=2)
    ).run()
    assert aero["CL"] == pytest.approx(0.691, rel=0.03)


def test_control_surface_names_are_unique():
    """A flap that spans two sections is one control surface."""
    wing = make_simple_wing(*[([0, y, 0], 1) for y in range(4)])
    for xsec, name in zip(wing.xsecs, ["flap", "flap", "aileron"]):
        xsec.control_surfaces = [ControlSurface(name=name)]
    assert wing.get_control_surface_names() == ["flap", "aileron"]


def test_wing_without_span_raises():
    with pytest.raises(ValueError, match="no span"):
        make_simple_wing(([0, 0, 0], 1), ([1, 0, 0], 1)).span()


if __name__ == "__main__":
    pytest.main()
