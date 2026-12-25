import warnings

import casadi as cas
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.optimization._casadi_engine import from_casadi, to_casadi
from aerosandbox import Airfoil, ControlSurface, Wing, WingXSec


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


def test_wing_with_a_step_in_chord_and_symbolic_geometry():
    """
    Optimizes a wing with a step in chord, whose span and chord are variables, and compares gradients
    with finite differences. (Before, the frame at the step, and so the forces and the mass, were NaN.)
    """

    def make_wing(semispan, chord):
        return make_simple_wing(
            ([0, 0, 0], chord),
            ([0, semispan / 2, 0], chord),
            ([0.1, semispan / 2, 0], chord / 2),
            ([0.1, semispan, 0], chord / 2),
        )

    outputs = {
        "volume": lambda wing: wing.volume(),
        "aerodynamic center": lambda wing: wing.aerodynamic_center()[0],
        "mass": lambda wing: wing.mass_properties(density=1).mass,
        "CL": lambda wing: asb.LiftingLine(
            asb.Airplane(wings=[wing]),
            asb.OperatingPoint(velocity=20, alpha=5),
            spanwise_resolution=2,
        ).run()["CL"],
    }
    symbols = cas.MX.sym("semispan"), cas.MX.sym("chord")
    wing = make_wing(*(from_casadi(x, 1.0) for x in symbols))
    assert [wing._section_has_span(i) for i in range(3)] == [True, False, True]

    for name, f in outputs.items():
        value = to_casadi(f(wing))
        evaluate = cas.Function(
            "f", symbols, [value, *(cas.gradient(value, x) for x in symbols)]
        )
        results = [float(result) for result in evaluate(4, 1)]
        h = 1e-4
        expected = [
            f(make_wing(4, 1)),
            (f(make_wing(4 + h, 1)) - f(make_wing(4 - h, 1))) / (2 * h),
            (f(make_wing(4, 1 + h)) - f(make_wing(4, 1 - h))) / (2 * h),
        ]
        assert results == pytest.approx(expected, rel=1e-4, abs=1e-6), name

    opti = asb.Opti()
    wing = make_wing(opti.variable(init_guess=4), opti.variable(init_guess=1))
    opti.subject_to([wing.area() == 6, wing.span() < 10])
    opti.minimize(wing.volume())
    sol = opti.solve(verbose=False)
    assert sol(wing.span()) == pytest.approx(10, rel=1e-3)
    assert sol(wing.xsecs[0].chord) == pytest.approx(0.8, rel=1e-3)


@pytest.mark.parametrize("init_guess", [4, 8])
def test_symbolic_section_that_can_have_a_span_is_not_a_step(init_guess):
    """
    The outer panel of this wing begins at the end of the center section, which is at most 5 m long. It has
    no span at an initial guess of 4 m, but the solution is at 8 m, and must contain its lift.
    """
    opti = asb.Opti()
    semispan = opti.variable(init_guess=init_guess, lower_bound=1, upper_bound=12)
    wing = make_simple_wing(
        ([0, 0, 0], 1), ([0, np.minimum(semispan, 5), 0], 1), ([0, semispan, 0], 0.4)
    )

    def get_CL(wing):
        airplane = asb.Airplane(wings=[wing], s_ref=10, c_ref=1, b_ref=10)
        op_point = asb.OperatingPoint(velocity=20, alpha=5)
        return asb.LiftingLine(airplane, op_point, spanwise_resolution=2).run()["CL"]

    CL = get_CL(wing)
    opti.minimize((semispan - 8) ** 2)
    sol = opti.solve(verbose=False)
    assert sol(CL) == pytest.approx(get_CL(sol(wing)), rel=1e-6)


def test_which_symbolic_sections_have_a_span():
    """
    Only a section whose cross-sections have the same y and z for all values of the variables is a step.

    The initial guess does not matter: at 1, only the sections with "a symbol" have a span.
    """
    opti = asb.Opti()
    x, b = opti.variable(init_guess=0), opti.variable(init_guess=1)

    def has_span(yz_a, yz_b, transform=lambda wing: wing):
        wing = make_simple_wing(([0, *yz_a], 1), ([x, *yz_b], 1))
        wing = transform(wing)
        return [wing._section_has_span(i) for i in range(len(wing.xsecs) - 1)]

    steps = {
        "numbers": [(2, 0.3), (2, 0.1 + 0.2)],
        "the same formula, written twice": [
            (b / 2, b * np.sind(5)),
            (b / 2, b * np.sind(5)),
        ],
        "different formulas": [(0.7 * b - 0.2 * b, 0), (b / 2, 0)],
    }
    for name, step in steps.items():
        assert has_span(*step) == [False], name
        assert has_span(*step, lambda wing: wing.translate([1, 2, 3])) == [False], name
        assert has_span(*step, lambda w: w.subdivide_sections(3)) == [False] * 3, name

    with_span = {
        "numbers": [(2, 0), (2.1, 0)],
        "a symbol": [(b, 0), (2 * b, 0)],
        "a span only above 5": [(np.minimum(b, 5), 0), (b, 0)],
        "a span only between 3 and 4": [(b, 0), (b, np.fmax(0, (b - 3) * (4 - b)))],
        "a span only above 2,000": [(b, 0), (b, np.maximum(b - 2000, 0))],
    }
    for name, section in with_span.items():
        assert has_span(*section) == [True], name

    black_box = asb.black_box(lambda b: 2 * b)
    assert has_span((b, 0), (black_box(b), 0)) == [True]


def test_control_surface_without_effect_gives_a_warning():
    """A control surface extends to the next cross-section, so one on the last cross-section alone does nothing."""
    airfoil = asb.Airfoil("naca2412")
    flap, aileron = [asb.ControlSurface(name=name) for name in ("Flap", "Aileron")]

    def make_wing(*control_surfaces):
        return asb.Wing(
            name="Main Wing",
            xsecs=[
                asb.WingXSec([0, y, 0], airfoil=airfoil, control_surfaces=surfaces)
                for y, surfaces in enumerate(control_surfaces)
            ],
        )

    with pytest.warns(UserWarning, match=r"'Main Wing' has them: \['Aileron'\]") as w:
        make_wing([flap], [flap, aileron])
    assert w[0].filename == __file__

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make_wing([flap], [aileron], [flap, aileron])
        make_wing([flap], [])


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


def test_deform():
    """
    The points on the axis move by the displacements, and the sections twist about them, in the plane
    normal to the deformed axis.
    """
    wing = Wing(
        symmetric=True,
        xsecs=[
            WingXSec(
                xyz_le=[0.1 * y, y, 0.05 * y],
                chord=1 - 0.1 * y,
                twist=2,
                airfoil=Airfoil("naca0012"),
                control_surfaces=[ControlSurface(name="Flap")],
            )
            for y in np.linspace(0, 5, 6)
        ],
    )
    axis = 0.35
    y = np.linspace(0, 5, 6)
    heave, twist = 0.1 * y**2, -y
    deformed = wing.deform([0.01 * y, 0, heave], twist=twist, axis_x_over_c=axis)

    for i in range(6):
        before = wing._compute_xyz_of_WingXSec(i, axis, 0)
        after = deformed._compute_xyz_of_WingXSec(i, axis, 0)
        assert after == pytest.approx(
            before + np.array([0.01 * y[i], 0, heave[i]]), abs=5e-3
        )
        assert deformed.xsecs[i].twist == 2 + twist[i]
        assert deformed.xsecs[i].chord == wing.xsecs[i].chord
    assert deformed.symmetric

    # The original wing stays as it is, and no change gives the same wing
    deformed.set_control_surface_deflections({"Flap": 10})
    assert wing.xsecs[0].control_surfaces[0].deflection == 0
    assert wing.xsecs[-1].twist == 2
    for a, b in zip(wing.deform().xsecs, wing.xsecs):
        assert a.xyz_le == pytest.approx(b.xyz_le)

    # Heave alone, the same everywhere, is a translation
    for a, b in zip(wing.deform([0, 0, 1]).xsecs, wing.translate([0, 0, 1]).xsecs):
        assert a.xyz_le == pytest.approx(b.xyz_le)

    with pytest.raises(ValueError, match="6 cross-sections"):
        wing.deform(twist=[1, 2])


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

    for xsec in subdivided.xsecs:  # These do not belong to the original
        xsec.twist = 99
    assert [xsec.twist for xsec in wing.xsecs] == [8, -2]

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


@pytest.mark.parametrize(
    "Analysis", [asb.VortexLatticeMethod, asb.LiftingLine, asb.NonlinearLiftingLine]
)
@pytest.mark.parametrize("spanwise_resolution", [1, 4])
def test_analyses_name_a_wing_without_cross_sections(Analysis, spanwise_resolution):
    airplane = asb.Airplane(wings=[w(), Wing(name="Empty", xsecs=[])])
    with pytest.raises(ValueError, match="Wing 'Empty' has no cross-sections"):
        Analysis(
            airplane,
            asb.OperatingPoint(velocity=20, alpha=3),
            spanwise_resolution=spanwise_resolution,
        ).run()


if __name__ == "__main__":
    pytest.main()


half_wings = {  # Leading edge and chord of each cross-section
    "swept, tapered": [([0, 0, 0], 1), ([2.8, 4, 0], 0.4)],
    "swept forward, dihedral": [([0, 0, 0], 1), ([-1, 4, 0.7], 0.7)],
    "cranked, winglet": [
        ([0, 0, 0], 1.2),
        ([0.3, 1, 0], 1),
        ([1.5, 4, 0.2], 0.5),
        ([1.9, 4, 1], 0.3),
    ],
}


@pytest.mark.parametrize("has_center_section", [False, True])
@pytest.mark.parametrize("name", half_wings)
def test_wing_given_from_tip_to_tip(name, has_center_section):
    """
    A wing can be given as one half with `symmetric=True`, or from tip to tip. The sweep, taper and dihedral used to
    compare the two tips in the second case, so the sweep was always 0.
    """
    half = half_wings[name]
    left = [([x, -y, z], chord) for (x, y, z), chord in half[:0:-1]]

    def make_wing(xsecs, symmetric):
        return asb.Wing(
            symmetric=symmetric,
            xsecs=[asb.WingXSec(xyz_le=xyz, chord=chord) for xyz, chord in xsecs],
        )

    if (
        has_center_section
    ):  # A straight part from y = -1 to 1, without a cross-section at the root
        half = [(half[0][0], half[0][1])] + [
            ([x, y + 1, z], chord) for (x, y, z), chord in half
        ]
        left = [([x, -y, z], chord) for (x, y, z), chord in half[:0:-1]]
        full = left + half[1:]
    else:
        full = left + half
    reference = make_wing(half, symmetric=True)

    for xsecs in (full, full[::-1]):
        wing = make_wing(xsecs, symmetric=False)
        assert wing.taper_ratio() == pytest.approx(reference.taper_ratio())
        for angle in ("mean_sweep_angle", "mean_dihedral_angle"):
            assert getattr(wing, angle)() == pytest.approx(
                getattr(reference, angle)(), abs=1e-9
            )


def test_sweep_of_wings_that_are_not_symmetric():
    def get_sweep(*points):
        return asb.Wing(
            xsecs=[asb.WingXSec(xyz_le=xyz, chord=1) for xyz in points]
        ).mean_sweep_angle()

    assert get_sweep([0, 0, 0], [1, 0, 1]) == pytest.approx(45)  # A fin
    assert get_sweep([0, -1, 0], [1, -2, 0]) == pytest.approx(45)  # A left half
    assert get_sweep([0, -2, 0], [4, 2, 0]) == pytest.approx(45)  # An oblique wing
    assert get_sweep([1, -1, 0], [0, 0, 0], [0, 1, 0]) == pytest.approx(22.5)


@pytest.mark.parametrize("init_guess", [[0, 1, 2], [-1, 0, 1], [0, 0, 0]])
def test_halves_of_a_wing_do_not_depend_on_the_initial_guess(init_guess):
    """The y coordinates are a single vector, whose elements can have different signs."""

    def analyze(y):
        wing = asb.Wing(
            xsecs=[
                WingXSec(xyz_le=[x, y[i], 0], chord=chord, twist=2)
                for i, (x, chord) in enumerate([(1, 0.5), (0, 1.5), (1, 0.5)])
            ]
        )
        aero = asb.AeroBuildup(
            asb.Airplane(wings=[wing], s_ref=10, c_ref=1, b_ref=10),
            asb.OperatingPoint(velocity=40, alpha=8),
            model_size="xsmall",
        ).run()
        return np.array([wing.taper_ratio(), aero["CL"], aero["CD"], aero["Cm"]])

    opti = asb.Opti()
    y = opti.variable(init_guess=init_guess)
    results = analyze(y)
    solution = np.array([-4.0, 0, 4])
    opti.subject_to(y == solution)
    opti.minimize(np.sum(y))
    sol = opti.solve(verbose=False)
    assert sol(results) == pytest.approx(analyze(solution), rel=1e-6)


def test_subdivided_wing_does_not_merge_tensors():
    """Two airfoils with the same values, but their own derivatives, are different."""
    torch = pytest.importorskip("torch")
    x = [torch.tensor(1.0, dtype=torch.float64, requires_grad=True) for _ in range(2)]
    reference = asb.KulfanAirfoil("naca2412")
    airfoils = [
        asb.KulfanAirfoil(
            lower_weights=reference.lower_weights,
            upper_weights=np.multiply(reference.upper_weights, xi),
        )
        for xi in x
    ]
    wing = make_simple_wing(([0, 0, 0], 1), ([0, 1, 0], 1))
    for xsec, airfoil in zip(wing.xsecs, airfoils):
        xsec.airfoil = airfoil
    middle = wing.subdivide_sections(4).xsecs[1].airfoil
    gradients = torch.autograd.grad(np.sum(middle.upper_weights), x)
    total = np.sum(reference.upper_weights)
    assert [g.item() for g in gradients] == pytest.approx([0.75 * total, 0.25 * total])


def test_sweep_and_taper_of_symbolic_wings_from_tip_to_tip():
    opti = asb.Opti()
    span = opti.variable(init_guess=4)

    def get_values(y_first, y_last):
        wing = asb.Wing(
            xsecs=[
                asb.WingXSec(xyz_le=[1, y_first, 0], chord=0.5),
                asb.WingXSec(xyz_le=[0, 0, 0], chord=1),
                asb.WingXSec(xyz_le=[2, y_last, 0], chord=0.25),
            ]
        )
        return np.array(
            [wing.mean_sweep_angle(), wing.taper_ratio(), wing.mean_dihedral_angle()]
        )

    for ends in [(-1, 1), (0.5, 1)]:  # In the second case, all of it is on one side
        symbolic = get_values(*[span / 2 * end for end in ends])
        assert opti.debug.value(symbolic, opti.initial()) == pytest.approx(
            np.array(get_values(*[2 * end for end in ends]), dtype=float), abs=1e-9
        )
