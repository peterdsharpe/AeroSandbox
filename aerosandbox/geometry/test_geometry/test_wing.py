import importlib.util
import warnings
from typing import Literal

import casadi as cas
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.optimization._casadi_engine import from_casadi, to_casadi
from aerosandbox import Airfoil, ControlSurface, Wing, WingXSec

# The ways to measure a span or an area of `Wing`
SpanType = Literal["xyz", "xy", "top", "yz", "front", "xz", "side", "x", "y", "z"]
AreaType = Literal["planform", "wetted", "xy", "projected", "top", "xz", "side", "yz"]


def make_simple_wing(*xsecs, **kwargs) -> Wing:
    """Creates a NACA 0012 wing from (xyz_le, chord) tuples."""
    return Wing(
        xsecs=[
            WingXSec(xyz_le=xyz_le, chord=chord, airfoil=Airfoil("naca0012"))
            for xyz_le, chord in xsecs
        ],
        **kwargs,
    )


def test_tapered_swept_wing_with_dihedral():
    """
    All measures of a wing against the formulas for trapezoids. Each side is 6.5 m long, as it goes 6 m out and 2.5 m
    up, with chords from 2 to 1 m. The quarter chord moves back by 0.75 m.
    """
    wing = make_simple_wing(
        ([3, 0, 0], 2), ([4, 6, 2.5], 1), symmetric=True, name="Wing"
    )
    spans: dict[SpanType, float] = {
        **dict.fromkeys(("yz", "front"), 13),
        **dict.fromkeys(("xy", "top"), 2 * np.hypot(0.75, 6)),
        **dict.fromkeys(("xz", "side"), 2 * np.hypot(0.75, 2.5)),
        "xyz": 2 * np.hypot(0.75, 6.5),
        **{"x": 1.5, "y": 12, "z": 5},
    }
    for type, span in spans.items():
        assert wing.span(type) == pytest.approx(span), type
        assert wing.span(type, per_section=True) == pytest.approx([span / 2]), type
    assert wing.span() == pytest.approx(13)

    perimeter = Airfoil("naca0012").perimeter()
    areas: dict[AreaType, float] = {
        "planform": 1.5 * 13,
        "wetted": 1.5 * 13 * perimeter,
        **dict.fromkeys(("xy", "top", "projected"), 1.5 * 12),
        **dict.fromkeys(("xz", "side"), 1.5 * 5),
    }
    for type, area in areas.items():
        assert wing.area(type) == pytest.approx(area), type
        assert wing.area(type, per_section=True) == pytest.approx([area / 2]), type
    assert wing.area() == pytest.approx(19.5)
    for method in (wing.span, wing.area):
        with pytest.raises(ValueError, match="type"):
            method("other")  # ty: ignore[invalid-argument-type]  # Not a type, on purpose

    assert wing.aspect_ratio() == pytest.approx(13**2 / 19.5)
    assert wing.taper_ratio() == 0.5
    assert wing.mean_geometric_chord() == pytest.approx(1.5)
    assert wing.mean_aerodynamic_chord() == pytest.approx(14 / 9)
    assert wing.mean_sweep_angle_deg() == pytest.approx(np.arctan2d(0.75, 6.5))
    assert wing.mean_sweep_angle_deg(x_nondim=0) == pytest.approx(np.arctan2d(1, 6.5))
    assert wing.mean_dihedral_angle_deg() == pytest.approx(np.arctan2d(2.5, 6))
    assert wing.mean_twist_angle_deg() == 0
    # The mean aerodynamic chord is at (1 + 2 * 0.5) / (3 * (1 + 0.5)) = 4/9 of the span
    for fraction in (0, 0.25):
        assert wing.aerodynamic_center(fraction) == pytest.approx(
            [3 + 4 / 9 + fraction * 14 / 9, 0, 2.5 * 4 / 9]
        )
    from aerosandbox.geometry import _chart

    (samples,), weights = _chart.samples([_chart.chart_of(Airfoil("naca0012"))])
    airfoil_area = float(np.sum(weights * samples[0] * samples[3]))  # Inside its curve (see `_chart`)
    volume = 13 / 3 * airfoil_area * (2**2 + 1**2 + 2 * 1)
    assert wing.volume() == pytest.approx(volume)
    assert wing.volume(per_section=True) == pytest.approx([volume / 2])
    with pytest.warns(DeprecationWarning, match="`_sectional` is now `per_section`"):  # Its name of before 5.0
        assert wing.volume(_sectional=True) == pytest.approx([volume / 2])  # ty: ignore[unknown-argument]  # On purpose
    with pytest.raises(TypeError, match="give `per_section` by name"):  # As 4.6's `wing.volume(True)`
        wing.aerodynamic_center(0.25, True)  # ty: ignore[too-many-positional-arguments]  # On purpose
    assert "Wing" in repr(wing)

    # The right side alone, and the same moved
    half = make_simple_wing(([3, 0, 0], 2), ([4, 6, 2.5], 1))
    assert half.span() == pytest.approx(6.5)
    assert half.area() == pytest.approx(9.75)
    assert half.volume() == pytest.approx(volume / 2)
    assert half.translate([1, 2, 3]).aerodynamic_center() == pytest.approx(
        [4 + 4 / 9 + 0.25 * 14 / 9, 2 + 6 * 4 / 9, 3 + 2.5 * 4 / 9]
    )


@pytest.mark.parametrize("symmetric", [True, False])
def test_mean_twist_angle_of_tapered_wing(symmetric):
    """The part with the longer chord counts more, so the mean stays the same if the wing is subdivided."""
    wing = Wing(
        symmetric=symmetric,
        xsecs=[
            WingXSec(xyz_le=[0, y, 0], chord=chord, twist_deg=twist)
            for y, chord, twist in [(0, 2, 0), (3, 1, -3), (4, 0.5, 2)]
        ],
    )
    # The integrals of chord * twist and of chord, over both sections
    mean_twist = (3 * (0 - 3) / 2 + 1 * (-3 + 1) / 2) / (3 * 1.5 + 1 * 0.75)
    assert wing.mean_twist_angle_deg() == pytest.approx(mean_twist, rel=1e-3)
    assert wing.subdivide_sections(20).mean_twist_angle_deg() == pytest.approx(
        mean_twist, rel=1e-3
    )


def test_twist_turns_about_the_leading_edge():
    """
    The quarter chord goes down, and with it the aerodynamic center. Averages are by area. (This is measured along the
    quarter-chord line, which is not quite straight here, so they differ by less than 0.1%.)
    """
    wing = Wing(
        symmetric=True,
        xsecs=[
            WingXSec(
                xyz_le=[0, y, 0], chord=2, twist_deg=twist, airfoil=Airfoil("mh60")
            )
            for y, twist in [(0, 30), (1, 30), (3, 10)]
        ],
    )
    assert wing.mean_twist_angle_deg() == pytest.approx((1 * 30 + 2 * 20) / 3, rel=1e-3)
    points = wing.mesh_line(x_nondim=1)
    assert points[0] == pytest.approx([2 * np.cosd(30), 0, -2 * np.sind(30)])
    assert points[2] == pytest.approx([2 * np.cosd(10), 3, -2 * np.sind(10)])
    assert wing.aerodynamic_center() == pytest.approx(
        [
            0.5 * (1 * np.cosd(30) + 2 * np.cosd(20)) / 3,
            0,
            -0.5 * (1 * np.sind(30) + 2 * np.sind(20)) / 3,
        ],
        abs=1e-3,
    )
    # A NumPy array of cross-sections, as from `np.array(wing.xsecs)[mask]`, worked in 4.4
    expected = Wing(symmetric=True, xsecs=wing.xsecs[::2]).area()
    wing.xsecs = np.array(wing.xsecs)[[True, False, True]]  # ty: ignore[invalid-assignment]  # On purpose
    assert wing.area() == pytest.approx(expected)


def make_panel(side: int = 1, order: int = 1, flap: float = 5.0) -> Wing:
    """A swept, tapered panel with dihedral, a cambered airfoil, washout and a flap, on the right (1) or the left (-1)."""
    xsecs = [
        WingXSec(
            xyz_le=[0.1 * y, side * y, 0.05 * y],
            chord=0.2 - 0.1 * y,
            twist_deg=3 - 4 * y,
            airfoil=Airfoil("naca4412"),
            control_surfaces=[ControlSurface(deflection_deg=flap, hinge_point=0.7)],
        )
        for y in (0, 0.5, 1)
    ]
    return Wing(xsecs=xsecs[::order])


def test_a_left_wing_is_the_mirror_image_of_the_right_one():
    """
    Positive twist is nose-up, and camber and flaps are right side up, whatever the order of the cross-sections: so a
    left wing, given from root to tip or from tip to root, is the left half of a symmetric wing. (In 4.x, a wing whose
    sections ran toward -y was upside down.) Its faces point outward, and its normals up.
    """
    right, left, reversed_left = make_panel(), make_panel(-1), make_panel(-1, -1)
    mirror = np.array([1, -1, 1])
    points, faces = right.mesh_body(method="quad")
    left_points, left_faces = left.mesh_body(method="quad")
    assert left_points == pytest.approx(points * mirror, abs=1e-15)
    assert np.array_equal(left_faces, faces[:, ::-1])
    left_points, left_faces = left.mesh_thin_surface(method="quad")
    points, faces = right.mesh_thin_surface(method="quad")
    assert left_points == pytest.approx(points * mirror, abs=1e-15)
    assert np.array_equal(left_faces, faces[:, ::-1])
    # The frames of a wing from tip to root are those from root to tip, in the other order
    for frame, reversed_frame in zip(left._compute_frames(), reversed_left._compute_frames()):
        assert reversed_frame == pytest.approx(frame[::-1], abs=1e-15)
    for axis, reversed_axis in zip(left._compute_frame_of_section(1), reversed_left._compute_frame_of_section(0)):
        assert reversed_axis == pytest.approx(axis, abs=1e-15)

    def mesh_volume(wing):
        points, faces = wing.mesh_body(method="tri")
        a, b, c = (points[faces[:, i]] for i in range(3))
        return np.sum(a * np.cross(b, c)) / 6

    p = np.array([[0.05, 0.3, 0.02], [0.1, 0.6, -0.01], [0.0, 0.2, 0.3]])
    mass = right.mass_properties(density=1, areal_density=1)
    assert mesh_volume(right) == pytest.approx(right.volume(), rel=5e-3)
    for wing in (left, reversed_left):
        assert mesh_volume(wing) == pytest.approx(mesh_volume(right), rel=1e-12 if wing is left else 1e-2)
        assert wing.signed_distance(p * mirror) == pytest.approx(right.signed_distance(p))
        left_mass = wing.mass_properties(density=1, areal_density=1)
        assert left_mass.mass == pytest.approx(mass.mass)
        assert left_mass.xyz_cg == pytest.approx(np.array(mass.xyz_cg) * mirror)
        faces, get_points, _ = wing._closed_skin(0.02)  # Of `Airplane.closed_surface()`
        a, b, c = (get_points(wing)[faces[:, i]] for i in range(3))
        assert np.sum(a * np.cross(b, c)) / 6 == pytest.approx(right.volume(), rel=2e-2)

    # A symmetric wing given from its tip is one body, as from its root
    symmetric = Wing(xsecs=right.xsecs, symmetric=True)
    for wing in (symmetric, Wing(xsecs=right.xsecs[::-1], symmetric=True)):
        (body,) = wing._get_bodies()
        assert body.xsecs[0].xyz_le == pytest.approx([0.1, -1, 0.05])

    # A fin either way up, which is upright when its sections run upward
    fin = Wing(xsecs=[WingXSec([0.1 * z, 0, z], 0.2, twist_deg=2, airfoil=Airfoil("naca2412")) for z in (0, 1)])
    upside_down = Wing(xsecs=fin.xsecs[::-1])
    for frame, reversed_frame in zip(fin._compute_frames(), upside_down._compute_frames()):
        assert reversed_frame == pytest.approx(frame[::-1], abs=1e-15)
    assert fin._compute_frames()[2][0] == pytest.approx([0, -1, 0], abs=0.05)


@pytest.mark.parametrize(
    "Analysis",
    [asb.AeroBuildup, asb.VortexLatticeMethod, asb.LiftingLine, asb.NonlinearLiftingLine],
)
def test_analyses_of_a_left_wing(Analysis):
    """A left wing, in either order, has the lift of the right one, and the opposite side force, roll and yaw."""
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=2)

    def run(wing):
        airplane = asb.Airplane(wings=[wing], s_ref=0.15, c_ref=0.15, b_ref=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Of NeuralFoil's models
            analysis = Analysis(airplane, op_point)
            aero = analysis.run()
        values = [float(aero[k]) for k in ("CL", "CD", "Cm", "CY", "Cl", "Cn")]
        if hasattr(analysis, "get_spanwise_loads"):  # From the first cross-section, here the root
            loads = analysis.get_spanwise_loads(axis_x_over_c=0.25)
            values += [float(loads[k]) for k in ("root_bending_moment", "root_torque", "root_shear")]
        return np.array(values)

    expected = run(make_panel())
    expected[3:6] *= -1
    assert expected[0] > 0.5  # A flap that is down, and camber that is up
    assert run(make_panel(-1)) == pytest.approx(expected, rel=1e-6, abs=1e-9)
    assert run(make_panel(-1, -1))[:6] == pytest.approx(expected[:6], rel=1e-6, abs=1e-9)


def make_airplane_in_order(order: int) -> asb.Airplane:
    """A right and a left panel, a tail and a fin, each with a cambered airfoil and a control surface, in any order."""

    def make_wing(points, chords, twists, airfoil, surface, symmetric=False, order=1):
        xsecs = [
            WingXSec(xyz_le=xyz, chord=c, twist_deg=t, airfoil=Airfoil(airfoil))
            for xyz, c, t in zip(points, chords, twists)
        ][::order]
        xsecs[0].control_surfaces = [surface]  # On the only section, in either order
        return Wing(name=surface.name, xsecs=xsecs, symmetric=symmetric)

    aileron = ControlSurface(name="aileron", symmetric=False, deflection_deg=3)
    return asb.Airplane(
        wings=[
            make_wing([[0, 0, 0], [0.1, 1, 0.05]], [0.2, 0.1], [2, -1], "naca4412", aileron),
            make_wing([[0, 0, 0], [0.1, -1, 0.05]], [0.2, 0.1], [2, -1], "naca4412", aileron, order=order),
            make_wing(
                [[0.8, 0, 0.05], [0.85, 0.3, 0.05]], [0.1, 0.07], [-2, -2], "naca0010",
                ControlSurface(name="elevator", deflection_deg=-2), symmetric=True, order=order,
            ),
            make_wing(
                [[0.8, 0, 0], [0.85, 0, 0.2]], [0.1, 0.07], [1, 0], "naca2412",
                ControlSurface(name="rudder", deflection_deg=2), order=order,
            ),
        ],
        xyz_ref=[0.05, 0, 0],
        s_ref=0.3,
        c_ref=0.15,
        b_ref=2,
    )


@pytest.mark.parametrize(
    "Analysis",
    [asb.AeroBuildup, asb.VortexLatticeMethod, asb.LiftingLine, asb.NonlinearLiftingLine, asb.Trim],
)
def test_airplane_does_not_depend_on_the_order_of_cross_sections(Analysis):
    """The wings of an airplane act on each other the same in either order: as the wakes of AeroBuildup."""
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=3, beta_deg=2, p=0.1, r=0.1)

    def run(order):
        airplane = make_airplane_in_order(order)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Of NeuralFoil's models
            if Analysis is asb.Trim:
                trim = asb.Trim(
                    airplane,
                    asb.OperatingPoint(velocity=20),
                    asb.MassProperties(mass=2, x_cg=0.05),
                    controls=["elevator"],
                    analysis=asb.AeroBuildup,
                )
                return np.array([trim.op_point.alpha_deg, *trim.deflections_deg.values(), trim.aero["Cl"]])
            aero = Analysis(airplane, op_point).run()
        return np.array([float(aero[k]) for k in ("CL", "CD", "Cm", "CY", "Cl", "Cn")])

    assert run(-1) == pytest.approx(run(1), rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("library", ["numpy", "torch", "jax", "opti"])
def test_twist_of_a_left_wing_in_any_library(library, request):
    """The sign of the twist comes from the direction of the first section, by a formula where it is not known."""

    def trailing_edge_height(y):  # Of the tip: up, for washout
        wing = Wing(
            xsecs=[
                WingXSec(np.stack([0 * y, k * y, 0 * y]), 0.2, twist_deg=-5 * k, airfoil=Airfoil("naca0012"))
                for k in (0, 1)
            ]
        )
        return wing._compute_points(1.0)[1, 2]

    expected = 0.2 * np.sind(5)
    if library == "numpy":
        values = [trailing_edge_height(y) for y in (-1.0, 1.0)]
    elif library == "torch":
        torch = pytest.importorskip("torch")
        values = [trailing_edge_height(torch.tensor(y, dtype=torch.float64)).item() for y in (-1.0, 1.0)]
    elif library == "jax":
        jax = request.getfixturevalue("jax_with_double_precision")
        values = jax.vmap(jax.jit(trailing_edge_height))(jax.numpy.array([-1.0, 1.0]))
    else:
        values = []
        for y0 in (-1.0, 1.0):
            opti = asb.Opti()
            y = opti.variable(init_guess=y0)
            opti.subject_to(y == y0)
            values.append(opti.solve(verbose=False)(trailing_edge_height(y)))
    assert np.array(values) == pytest.approx([expected, expected], abs=1e-15)


def test_frames_of_a_fin_whose_cant_an_optimizer_moves_through_vertical():
    """In an optimization, the sign of the span comes from the initial guess and holds: the frames keep turning with the
    fin through vertical, where two fins drawn on either side of it have frames a half-turn apart. The solve warns."""

    def fin(cant_deg):
        return Wing(
            xsecs=[
                WingXSec(xyz_le=[0, 0, 0], chord=1, airfoil=Airfoil("naca0012")),
                WingXSec(xyz_le=np.stack([0, np.sind(cant_deg), np.cosd(cant_deg)]), chord=1, airfoil=Airfoil("naca0012")),
            ]
        )

    opti = asb.Opti()
    cant = opti.variable(init_guess=10.0)
    opti.subject_to(cant == -10.0)
    frames = fin(cant)._compute_frames()  # x, y and z axes, one row per cross-section
    with pytest.warns(UserWarning, match="which way the wing"):
        moved = opti.solve(verbose=False)(frames)
    held = fin(-10.0)
    held._span_sign_given = 1.0  # As for the fin of the initial guess
    for axis, expected in zip(moved, held._compute_frames()):
        assert axis == pytest.approx(expected, abs=1e-12)
    _, y_drawn, z_drawn = fin(-10.0)._compute_frames()
    assert moved[1] == pytest.approx(-y_drawn, abs=1e-12)  # A half-turn about x
    assert moved[2] == pytest.approx(-z_drawn, abs=1e-12)


def test_a_left_wing_in_a_turned_frame():
    """A placed wing is a rigid copy of the one given: its frames turn with it, whichever way its sections run then."""
    for angle in (30.0, 180.0):
        wing = make_panel(-1)
        wing.frame = asb.Frame(axis="x", angle_deg=angle)
        (placed,) = asb.Airplane(parts=[wing]).wings
        c, s = np.cosd(angle), np.sind(angle)
        turn = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
        for frame, given in zip(placed._compute_frames(), make_panel(-1)._compute_frames()):
            assert frame == pytest.approx(given @ turn, abs=1e-12)


def test_is_entirely_symmetric():
    """Whether the airplane has no side forces without sideslip, so that analyses can leave them out."""

    def wing_with(deflection, symmetric):
        wing = make_simple_wing(([0, 0, 0], 1), ([0, 1, 0], 1), symmetric=True)
        wing.xsecs[0].control_surfaces = [
            ControlSurface(deflection_deg=deflection, symmetric=symmetric)
        ]
        return wing

    def fin(y=0, twist=0, airfoil="naca0012"):
        return Wing(
            xsecs=[
                WingXSec([0, y, z], twist_deg=twist, airfoil=Airfoil(airfoil))
                for z in (0, 1)
            ]
        )

    for wing, is_symmetric in [
        (wing_with(deflection=10, symmetric=True), True),
        (wing_with(deflection=0, symmetric=False), True),
        (wing_with(deflection=10, symmetric=False), False),
        (fin(), True),
        (fin(y=0.1), False),
        (fin(twist=1), False),
        (fin(airfoil="naca2412"), False),
        (fin(twist=asb.Opti().variable(init_guess=0.0)), False),  # Unknowns may make it so
        (fin(y=asb.Opti().variable(init_guess=0.0)), False),
    ]:
        assert wing.is_entirely_symmetric() == is_symmetric
        assert asb.Airplane(wings=[fin(), wing]).is_entirely_symmetric() == is_symmetric


@pytest.mark.parametrize("symmetric", [False, True])
def test_mesh_body_faces_point_outward(symmetric):
    """
    All faces of the mesh of a wing point outward, so that the volume that it encloses is that of
    the wing. (Before, the tip, the trailing edge, and the mirrored half were
    inside out, so symmetric wings enclosed a volume of zero.)
    """
    wing = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, 0.1, 0], chord=1, airfoil=Airfoil("naca4412")),
            WingXSec([0.2, 3, 0.2], 0.6, twist_deg=3, airfoil=Airfoil("naca0012")),
        ],
        symmetric=symmetric,
    )
    points, quads = wing.mesh_body(method="quad", chordwise_resolution=40)
    n_sides = 1 + symmetric
    assert points.shape == (n_sides * 2 * 81, 3)
    # The surface, the trailing edge, and the two tips
    assert quads.shape == (n_sides * (80 + 1 + 2 * 40), 4)

    points, triangles = wing.mesh_body(method="tri", chordwise_resolution=40)
    a, b, c = (points[triangles[:, i]] for i in range(3))
    volume = np.sum(a * np.cross(b, c)) / 6  # By the divergence theorem
    assert volume == pytest.approx(wing.volume(), rel=0.01)
    # Each edge belongs to two triangles, which go along it in opposite directions. (At the leading edge, each tip has
    # a quadrilateral with only three different corners, and so a triangle with two.)
    triangles = triangles[[len(set(t)) == 3 for t in triangles.tolist()]]
    edges = np.concatenate([triangles[:, [i, (i + 1) % 3]] for i in range(3)])
    edges = {tuple(edge) for edge in edges.tolist()}
    assert len(edges) == 3 * len(triangles)
    assert edges == {(end, start) for start, end in edges}


def test_mesh_thin_surface():
    """The mean camber surface: its area, its order of points and faces, and its normal vectors, which point up."""
    wing = make_simple_wing(([0, 0.5, 0], 2), ([1, 3, 1], 1), symmetric=True)
    points, quads = wing.mesh_thin_surface(method="quad", chordwise_resolution=4)
    assert points.shape == (20, 3)
    assert quads.shape == (8, 4)
    # Panels are cosine-spaced from the leading edge. In each, from left to right: front, back, back, front
    c = 0.5 - 0.5 * np.cosd(45)
    root, tip = [[0, 0.5, 0], [2 * c, 0.5, 0]], [[1 + c, 3, 1], [1, 3, 1]]
    assert points[quads[0]] == pytest.approx(np.array(root + tip), abs=1e-9)
    mirror = np.array([1, -1, 1])
    assert points[quads[4]] == pytest.approx(np.array(tip[::-1] + root[::-1]) * mirror)
    assert points[quads[3, 1:3], 0] == pytest.approx(2)

    points, triangles = wing.mesh_thin_surface(method="tri", chordwise_resolution=4)
    a, b, c = (points[triangles[:, i]] for i in range(3))
    normals = np.cross(b - a, c - a)
    assert np.all(normals[:, 2] > 0)
    assert np.sum(np.linalg.norm(normals, axis=1)) / 2 == pytest.approx(
        wing.area(), rel=1e-3
    )

    cambered = Wing(
        xsecs=[WingXSec([0, y, 0], airfoil=Airfoil("naca4412")) for y in (0, 1)]
    )
    for add_camber, height in [(True, 0.04), (False, 0)]:
        points, _ = cambered.mesh_thin_surface(add_camber=add_camber)
        assert np.max(points[:, 2]) == pytest.approx(height, abs=1e-4)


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
    half_span = opti.variable(init_guess=3, lower=1)
    wing = asb.Wing(
        xsecs=[
            asb.WingXSec(
                xyz_le=[0, 0, 0], chord=1, twist_deg=2, airfoil=asb.Airfoil("naca0012")
            ),
            asb.WingXSec(
                xyz_le=[0.2, half_span, 0.2],
                chord=0.6,
                twist_deg=0,
                airfoil=asb.Airfoil("naca0012"),
            ),
        ],
        symmetric=True,
    )

    ac = wing.aerodynamic_center()  # should not raise
    opti.minimize(ac[0])
    sol = opti.solve(verbose=False)

    assert np.all(np.isfinite(sol(ac)))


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


@pytest.mark.parametrize("library", ["opti", "torch", "jax"])
def test_effective_aspect_ratio_is_smooth_where_the_root_crosses_the_plane(library, request):
    """
    The fictitious center of a symmetric wing comes from the y of its root, not the smallest |y| of its cross-sections,
    whose kink an optimizer would meet where the root crosses y = 0 (Peter Sharpe's rule, 2026-12-27). The slope is the
    same on both sides, and equals central differences in each library. (The minimum gave -5.32 and 0.013.)
    """
    from aerosandbox.numpy._dispatch import gradient_of

    def effective_aspect_ratio(r):
        xyz_le = [np.stack([0.5 * y + 0 * r, y + r * (1 - y / 3), 0.1 * y + 0 * r]) for y in (0, 3)]
        wing = Wing(xsecs=[WingXSec(xyz, 1 - y / 6, airfoil=Airfoil("naca0012")) for xyz, y in zip(xyz_le, (0, 3))], symmetric=True)
        return wing.aspect_ratio("effective")

    like = None
    if library == "torch":
        torch = pytest.importorskip("torch")
        like = torch.tensor(0.0, dtype=torch.float64)
    elif library == "jax":
        jax = pytest.importorskip("jax")
        request.getfixturevalue("jax_with_double_precision")
        like = jax.numpy.asarray(0.0)
    h = 1e-6
    slopes = []
    for r in (-1e-3, 1e-3):
        difference = (effective_aspect_ratio(r + h) - effective_aspect_ratio(r - h)) / (2 * h)
        slope = float(np.get_value(gradient_of(effective_aspect_ratio, r, like=like)))
        assert slope == pytest.approx(difference, rel=1e-6)
        slopes.append(slope)
    assert slopes[0] == pytest.approx(slopes[1], abs=1e-4)


def draw_symmetric_wing(rows, side=1, order=1) -> Wing:
    """A symmetric wing from (xyz_le, chord, twist, control surfaces) rows from the root, on the right (1) or the left
    (-1) side, from its root (1) or its tip (-1). A section's control surfaces belong to the cross-section where it starts."""
    surfaces = [row[3] for row in rows[::order]]
    if order == -1:
        surfaces = surfaces[1:] + [[]]
    return Wing(
        symmetric=True,
        xsecs=[
            WingXSec(
                xyz_le=np.array(xyz) * np.array([1, side, 1]), chord=chord, twist_deg=twist,
                airfoil=Airfoil("naca4412"), control_surfaces=surfs,
            )
            for (xyz, chord, twist, _), surfs in zip(rows[::order], surfaces)
        ],
    )


DRAWN_WING = [
    ([0.0, 0.3, 0.05], 1.2, 3.0, []),
    ([0.15, 2.0, 0.2], 1.0, 1.0, [ControlSurface(name="flap", hinge_point=0.75, deflection_deg=6)]),
    ([0.5, 4.5, 0.6], 0.5, -2.0, []),
]


def test_symmetric_wing_drawn_any_way():
    """
    The root of a symmetric wing is its first cross-section, as in 4.6, AVL and OpenVSP, unless only its last one lies
    on the plane of symmetry (Peter Sharpe's ruling, 2027-01-02). So it has the same measures drawn on the right or
    the left, and drawn from its tip to a root on the plane; drawn from its tip with a gap at its root, its taper, sweep
    and dihedral are those from the tip, as in 4.6, but the gap, a distance of the whole wing from the plane, is measured
    at the end nearer the plane, so the references stay, as in 4.6.3 (which measured it at the nearest quarter chord,
    within 0.05%); 4.6.3 gave a wing drawn on the left 180 deg minus its dihedral. (Earlier 5.0 builds took the tip of a
    wing drawn on the left from its root for its root: a taper ratio of 2.4 for 0.42, and a span with the center of
    -0.52 m for 9.08 m.)
    """
    points = np.array([[0.3, 0, 0], [0.3, 0.2, 0], [0.3, 2.5, 0.2], [0.2, -3, 0.3], [0.6, 4.6, 0.6]])

    def measures(wing):
        mass = wing.mass_properties(density=1, areal_density=1, linear_density=1)
        return [
            wing.span(include_centerline_distance=True), wing.area(include_centerline_distance=True),
            wing.taper_ratio(), wing.mean_aerodynamic_chord(), wing.mean_twist_angle_deg(),
            wing.aspect_ratio("effective"), wing.mean_sweep_angle_deg(), wing.mean_dihedral_angle_deg(),
            *wing.aerodynamic_center(), mass.mass, *mass.xyz_cg, *np.ravel(mass.inertia_tensor),
            *wing.signed_distance(points),
        ]  # fmt: skip

    right = measures(draw_symmetric_wing(DRAWN_WING))
    assert right[:3] == pytest.approx([9.0775, 8.0875, 0.4167], abs=1e-4)
    assert measures(draw_symmetric_wing(DRAWN_WING, -1)) == pytest.approx(right, rel=1e-9, abs=1e-12)
    for side in (1, -1):  # From the tip, with the gap at the root: the references as from the root
        tip_first = draw_symmetric_wing(DRAWN_WING, side, -1)
        airplane = asb.Airplane(wings=[tip_first])
        assert [airplane.b_ref, airplane.s_ref] == pytest.approx(right[:2], rel=1e-12)
        assert tip_first.taper_ratio() == pytest.approx(1 / right[2])
        assert tip_first.mean_dihedral_angle_deg() == pytest.approx(right[7] - 180)  # Down from the tip, outward

    # A root drawn on the plane adds nothing, though its twist and dihedral swing its quarter chord off the plane; drawn
    # from the tip, the root is the last cross-section, the only one on the plane
    on_plane = [([0.0, 0.0, 0.0], 1.2, 3.0, []), *DRAWN_WING[1:]]
    right = measures(draw_symmetric_wing(on_plane))
    for side, order in [(-1, 1), (1, -1), (-1, -1)]:
        drawn = draw_symmetric_wing(on_plane, side, order)
        assert drawn.span(include_centerline_distance=True) == drawn.span()
        assert measures(drawn) == pytest.approx(right, rel=1e-9, abs=1e-12)

    # A twin fin's root is its first cross-section, in any cant, also where turning it to vertical left a rounding in y
    for cant in (80.0, 90.0, 90.0 + 1e-13, 100.0):
        rows = [([3, 0.8, 0], 0.6, 0.0, []), ([3.2, 0.8 + 1.5 * np.cosd(cant), 1.5 * np.sind(cant)], 0.4, 0.0, [])]
        for side in (1, -1):
            for order in (1, -1):
                fin = draw_symmetric_wing(rows, side, order)
                assert fin.taper_ratio() == pytest.approx((0.4 / 0.6) ** order), (cant, side, order)
                assert fin.mean_dihedral_angle_deg() == pytest.approx(cant if order == 1 else cant - 180), (cant, side)


def test_optimization_where_the_root_crosses_the_plane():
    """
    Which end is nearer the plane of symmetry, where the gap at the centerline is measured, comes from the initial guess,
    and holds: an optimizer moves that end through the plane smoothly. Where the initial guess changes so that the other
    end would be nearer, the solve warns.
    """

    def span(root_y):
        wing = make_simple_wing(([0, root_y, 0], 1), ([0.5, 4, 1], 0.5), symmetric=True)
        return wing.span(include_centerline_distance=True)

    opti = asb.Opti()
    root_y = opti.variable(init_guess=0.5)
    opti.minimize((span(root_y) - span(-0.2)) ** 2)
    solution = opti.solve(verbose=False)
    assert solution(root_y) == pytest.approx(-0.2, abs=1e-6)

    opti.set_initial(root_y, 4.5)  # Farther than the tip
    with pytest.warns(UserWarning, match="which end of the wing"):
        opti.solve(verbose=False)


def test_root_of_winglets_fins_and_one_sided_wings():
    """
    The root is the first cross-section in any lean (Peter Sharpe's ruling, 2027-01-02): a winglet on the tip of a wing
    with dihedral, which leans toward the centerline with the wing's normal, keeps its taper, sweep and dihedral as its
    lean passes vertical, in numbers and in an `Opti`. (In earlier 5.0 builds, the end nearer the plane was
    the root, so 0.7 deg of lean either side of vertical turned a taper of 0.5 into 2.0.) A wing with `symmetric=False`
    is measured from its first cross-section too, and a left one has the dihedral of a right one (4.6.3 gave 170 deg for
    10).
    """

    def winglet(lean_deg):
        tip = [0.3, 0.8 * np.sind(lean_deg), 0.8 * np.cosd(lean_deg)]  # Leaning out (+) or in (-) from vertical
        on_tip = asb.Frame(on=asb.On(1.0, 0.0))
        return make_simple_wing(([0, 0, 0], 0.6), (tip, 0.3), name="Winglet", frame=on_tip)  # Mirrored with its wing

    def placed(lean_deg):
        wing = make_simple_wing(([0, 0, 0], 1), ([0.2, 5, 0.3], 0.6), symmetric=True, parts=[winglet(lean_deg)])
        return asb.Airplane(wings=[wing]).wings[1]

    for lean in (-5.0, -0.7, 0.0, 0.7, 5.0):
        w = placed(lean)
        assert w.taper_ratio() == pytest.approx(0.5), lean
        assert w.mean_sweep_angle_deg() > 0 and 80 < w.mean_dihedral_angle_deg() < 100, lean
    dihedrals = [float(placed(lean).mean_dihedral_angle_deg()) for lean in (-0.7, 0.0, 0.7)]
    assert dihedrals[1] - dihedrals[0] == pytest.approx(dihedrals[2] - dihedrals[1], rel=1e-2)  # No jump at vertical

    # In an optimization whose lean crosses vertical: the root and the side, held at the initial guess, hold there (which
    # way the winglet runs along its span is held too, and turns its frames over there, as for any fin)
    target = placed(3.0).mean_dihedral_angle_deg()
    opti = asb.Opti()
    lean = opti.variable(init_guess=-2.0)
    w = placed(lean)
    opti.minimize((w.mean_dihedral_angle_deg() - target) ** 2)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        sol = opti.solve(verbose=False)
    held = " ".join(str(warning.message) for warning in record)
    assert "its root" not in held and "which side" not in held, held
    assert sol(lean) == pytest.approx(3, abs=1e-4) and sol(w.taper_ratio()) == pytest.approx(0.5)

    # Wings with `symmetric=False`: a right wing, the same reversed, and a left wing
    right = make_simple_wing(([0, 0, 0], 1), ([0.2, 5, 5 * np.tand(10)], 0.5))
    reversed_ = make_simple_wing(([0.2, 5, 5 * np.tand(10)], 0.5), ([0, 0, 0], 1))
    left = make_simple_wing(([0, 0, 0], 1), ([0.2, -5, 5 * np.tand(10)], 0.5))
    assert [right.taper_ratio(), right.mean_dihedral_angle_deg()] == pytest.approx([0.5, 10])
    assert [left.taper_ratio(), left.mean_dihedral_angle_deg()] == pytest.approx([0.5, 10])
    assert [left.mean_sweep_angle_deg()] == pytest.approx([right.mean_sweep_angle_deg()])
    assert [reversed_.taper_ratio(), reversed_.mean_dihedral_angle_deg()] == pytest.approx([2, -10])  # From its tip

    # A box wing, both of whose ends lie on the plane of symmetry: from its first cross-section, whichever it is
    box = [([0, 0, 0], 1.0), ([0.2, 2, 0], 0.8), ([0.2, 2, 1], 0.8), ([0.5, 0, 1], 0.6)]
    for order, taper, dihedral in ((1, 0.6, 90), (-1, 1 / 0.6, -90)):
        wing = make_simple_wing(*box[::order], symmetric=True)
        assert [wing.taper_ratio(), wing.mean_dihedral_angle_deg()] == pytest.approx([taper, dihedral]), order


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
    ### instead of at once. (AeroBuildup gives the step 3.1% more lift, the vortex lattice 0.4% less.)
    smooth_wing = make_simple_wing(
        ([0, 0, 0], 1), ([0, 1.9, 0], 1), ([0.25, 2.1, 0], 0.5), ([0.25, 4, 0], 0.5)
    )
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=5)
    for analysis in [asb.AeroBuildup, asb.VortexLatticeMethod, asb.LiftingLine]:
        CL, CL_smooth = [
            analysis(asb.Airplane(wings=[w]), op_point).run()["CL"]
            for w in (wing, smooth_wing)
        ]
        assert np.all(CL == pytest.approx(CL_smooth, rel=0.035))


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
        "CL": lambda wing: asb.VortexLatticeMethod(
            asb.Airplane(wings=[wing]),
            asb.OperatingPoint(velocity=20, alpha_deg=5),
            spanwise_resolution=1,
            chordwise_resolution=1,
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


def test_jax_reverse_mode_at_a_step_in_chord_whose_place_is_a_variable(jax_with_double_precision):
    """
    A step in chord at y = x, a variable. (Before, JAX's reverse mode gave NaN: the slope of the norm of the step's
    zero-length direction, which is NaN at zero in JAX, though the step's direction does not use it.)
    """
    jax = jax_with_double_precision

    def measures(x):
        wing = make_simple_wing(([0, 0, 0], 1), ([0, x, 0], 1), ([0, x, 0], 0.7), ([0.2, 3, 0], 0.4))
        return np.stack([wing.area(), wing.aerodynamic_center()[0]])

    h = 1e-6
    expected = (measures(1.0 + h) - measures(1.0 - h)) / (2 * h)
    assert np.array(jax.jacrev(measures)(1.0)) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    "analysis, kwargs",
    [
        (asb.VortexLatticeMethod, dict(chordwise_resolution=1)),
        (asb.LiftingLine, dict(model_size="xsmall")),
    ],
)
def test_symbolic_section_that_can_have_a_span_is_not_a_step(analysis, kwargs):
    """
    The outer panel of this wing begins at the end of the center section, which is at most 5 m long. It has
    no span at an initial guess of 4 m, but the solution is at 8 m, and must contain its lift.
    """
    opti = asb.Opti()
    semispan = opti.variable(init_guess=4, lower=1, upper=12)
    wing = make_simple_wing(
        ([0, 0, 0], 1), ([0, np.minimum(semispan, 5), 0], 1), ([0, semispan, 0], 0.4)
    )

    def get_CL(wing):
        airplane = asb.Airplane(wings=[wing], s_ref=10, c_ref=1, b_ref=10)
        op_point = asb.OperatingPoint(velocity=20, alpha_deg=5)
        return analysis(airplane, op_point, spanwise_resolution=2, **kwargs).run()["CL"]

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
    copy_of_wing.set_control_surface_deflections(deflections_deg={"flap": 10})
    assert wing.xsecs[0].control_surfaces[0].deflection_deg == 0
    assert copy_of_wing.xsecs[0].control_surfaces[0].deflection_deg == 10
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
                twist_deg=2,
                airfoil=Airfoil("naca0012"),
                control_surfaces=[ControlSurface(name="Flap")],
            )
            for y in np.linspace(0, 5, 6)
        ],
    )
    axis = 0.35
    y = np.linspace(0, 5, 6)
    heave, twist = 0.1 * y**2, -y
    displacements = np.stack([0.01 * y, 0 * y, heave], axis=-1)  # (n_xsecs, 3)
    deformed = wing.deform(xyz_displacements=displacements, twist_deg=twist, axis_x_over_c=axis)

    for i in range(6):
        before = wing._compute_xyz_of_WingXSec(i, axis, 0)
        after = deformed._compute_xyz_of_WingXSec(i, axis, 0)
        assert after == pytest.approx(
            before + np.array([0.01 * y[i], 0, heave[i]]), abs=5e-3
        )
        assert deformed.xsecs[i].twist_deg == 2 + twist[i]
        assert deformed.xsecs[i].chord == wing.xsecs[i].chord
    assert deformed.symmetric

    # The original wing stays as it is, and no change gives the same wing
    deformed.set_control_surface_deflections(deflections_deg={"Flap": 10})
    assert wing.xsecs[0].control_surfaces[0].deflection_deg == 0
    assert wing.xsecs[-1].twist_deg == 2
    for a, b in zip(wing.deform().xsecs, wing.xsecs):
        assert a.xyz_le == pytest.approx(b.xyz_le)

    # Heave alone, the same everywhere, is a translation
    for a, b in zip(wing.deform(xyz_displacements=[0, 0, 1]).xsecs, wing.translate([0, 0, 1]).xsecs):
        assert a.xyz_le == pytest.approx(b.xyz_le)

    with pytest.raises(ValueError, match="6 cross-sections"):
        wing.deform(twist_deg=[1, 2])
    with pytest.raises(ValueError, match=r"the shape \(6, 3\).*vmap"):
        wing.deform(xyz_displacements=np.stack([displacements, displacements]))  # A batch: one wing at a time
    with pytest.raises(ValueError, match=r"the shape \(6, 3\)"):
        wing.deform(xyz_displacements=displacements.T)  # The components first, as in AeroSandbox 4
    with pytest.raises(ValueError, match=r"rows of different lengths.*np.stack"):
        wing.deform(xyz_displacements=[0, 0, heave])  # AeroSandbox 4's layout under the new name
    # The calls of AeroSandbox 4 raise errors that name the argument, also with 3 cross-sections, where the shapes agree
    three = wing.copy()
    three.xsecs = three.xsecs[:3]
    with pytest.raises(TypeError, match="give `xyz_displacements`"):
        three.deform([[0, 0, 0], [0, 0, 0], [0, 0.1, 0.2]])  # ty: ignore[too-many-positional-arguments]  # On purpose
    with pytest.raises(TypeError, match="displacements"):
        three.deform(displacements=[0, 0, 1])  # ty: ignore[unknown-argument]  # On purpose


def test_deform_by_tensors():
    """Tensors of PyTorch, in single precision and with derivatives, deform a wing as NumPy's arrays do."""
    torch = pytest.importorskip("torch")
    wing = Wing(
        symmetric=True,
        xsecs=[WingXSec(xyz_le=[0.1 * y, y, 0], chord=1, airfoil=Airfoil("naca0012")) for y in range(4)],
    )
    y = np.linspace(0, 1, 4)
    numbers = np.stack([0 * y, 0 * y, 0.1 * y**2], axis=-1)
    expected = wing.deform(xyz_displacements=numbers, twist_deg=-y)
    displacements = torch.tensor(numbers, dtype=torch.float32, requires_grad=True)
    twist = torch.tensor(-y, dtype=torch.float32, requires_grad=True)
    deformed = wing.deform(xyz_displacements=displacements, twist_deg=twist)
    for a, b in zip(deformed.xsecs, expected.xsecs):
        assert a.xyz_le.dtype == torch.float32
        assert np.get_value(a.xyz_le) == pytest.approx(b.xyz_le, abs=1e-6)
        assert np.get_value(a.twist_deg) == pytest.approx(b.twist_deg, abs=1e-6)
    # The derivatives reach the tip: its leading edge rises with the heave there, and with the twist (nose up)
    tip = torch.as_tensor(deformed.xsecs[-1].xyz_le)
    tip_z, twist_z = torch.autograd.grad(tip[2], (displacements, twist))
    assert tip_z[-1, 2] == pytest.approx(1, abs=0.05) and twist_z[-1] > 0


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
    wing.set_control_surface_deflections(deflections_deg={"aileron": 10})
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
            WingXSec(
                xyz_le=[0, y, 0], chord=c, twist_deg=t, airfoil=Airfoil("naca0012")
            )
            for y, c, t in [(0, 2, 8), (5, 0.4, -2)]
        ],
    )
    wing.xsecs[0].control_surfaces = [asb.ControlSurface("flap")]
    subdivided = wing.subdivide_sections(4)
    trailing_edge = np.stack(subdivided.mesh_line(x_nondim=1), axis=0)
    assert np.allclose(np.diff(trailing_edge, 2, axis=0), 0)
    assert subdivided.xsecs[4].chord == 0.4
    assert subdivided.xsecs[4].twist_deg == -2

    for xsec in subdivided.xsecs:  # These do not belong to the original
        xsec.twist_deg = 99
    subdivided.set_control_surface_deflections(deflections_deg={"flap": 10})
    assert [xsec.twist_deg for xsec in wing.xsecs] == [8, -2]
    assert wing.xsecs[0].control_surfaces[0].deflection_deg == 0

    aero = asb.VortexLatticeMethod(
        asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=50, alpha_deg=2)
    ).run()
    assert aero["CL"] == pytest.approx(0.691, rel=0.03)


def test_lift_of_a_tapered_wing_with_changing_airfoils():
    """
    The surface between two cross-sections is ruled, so their airfoils count in proportion to their chords. Subdividing
    keeps this shape. Before, they counted only by their distance, which gave this wing 26% less lift with any number of
    sections.
    """
    chords = np.array([1, 0.3])
    airfoils = [Airfoil("ag35"), Airfoil("naca0012")]

    def make_wing(chords):
        return Wing(
            symmetric=True,
            xsecs=[
                WingXSec(xyz_le=[x, y, 0], chord=c, airfoil=airfoil)
                for x, y, c, airfoil in zip(
                    (0, 0.2), (0, 4), (chords[0], chords[1]), airfoils
                )
            ],
        )

    wing = make_wing(chords)
    middle = wing.subdivide_sections(2).xsecs[1]
    x = np.linspace(0.05, 0.95, 5)
    camber = sum(c * af.local_camber(x) for c, af in zip(chords, airfoils)) / 1.3
    assert middle.airfoil.local_camber(x) == pytest.approx(camber, abs=2e-4)
    assert wing.subdivide_sections(4).volume() == pytest.approx(wing.volume(), rel=0.01)

    def get_lift(airplane_wing, n):
        return asb.LiftingLine(
            asb.Airplane(wings=[airplane_wing], s_ref=1, c_ref=1, b_ref=1),
            asb.OperatingPoint(velocity=20),
            spanwise_resolution=n,
        ).run()["L"]

    lift = get_lift(wing, 4)
    assert get_lift(wing, 1) == pytest.approx(lift, rel=0.12)

    ### If the chords are variables, so are the airfoils in between
    opti = asb.Opti()
    symbolic_wing = make_wing(opti.variable(init_guess=chords))
    symbolic_lift = get_lift(symbolic_wing, 4)
    assert opti.value(symbolic_lift, opti.initial()) == pytest.approx(lift, rel=1e-9)
    symbolic_volume = symbolic_wing.subdivide_sections(4).volume()
    assert opti.value(symbolic_volume, opti.initial()) == pytest.approx(
        wing.volume(), rel=0.01
    )

    ### An optimized airfoil on another wing, in AeroBuildup too. The optimum, evaluated again with numbers, is the same.
    opti = asb.Opti()
    root = asb.KulfanAirfoil("naca0012")
    root.upper_weights = opti.variable(
        root.upper_weights, lower=0, upper=0.3
    )
    other = Wing(
        symmetric=True,
        xsecs=[WingXSec(xyz_le=[3, y, 0], chord=0.5, airfoil=root) for y in (0, 1)],
    )
    airplane = asb.Airplane(wings=[wing, other], s_ref=1, c_ref=1, b_ref=1)
    for analysis in (asb.LiftingLine, asb.AeroBuildup):
        aero = analysis(airplane, asb.OperatingPoint(velocity=20)).run()
        opti.minimize(-aero["L"])
        solution = opti.solve(verbose=False, max_iter=30)
        result = analysis(solution(airplane), asb.OperatingPoint(velocity=20)).run()
        assert result["L"] == pytest.approx(solution(aero["L"]), rel=1e-9)


def test_control_surface_area():
    """The part of the area of a section that is behind the hinge, or in front of it for a slat, on both sides."""
    wing = make_simple_wing(
        *[([0, y, z], 2) for y, z in [(0, 0), (1, 0), (3, 1), (4, 2)]], symmetric=True
    )
    wing.xsecs[0].control_surfaces = [ControlSurface(name="flap", hinge_point=0.7)]
    wing.xsecs[1].control_surfaces = [
        ControlSurface(name="aileron", hinge_point=0.75),
        ControlSurface(name="slat", hinge_point=0.1, trailing_edge=False),
    ]
    areas = {
        "flap": 0.3 * 2 * 1,
        "aileron": 0.25 * 2 * 5**0.5,
        "slat": 0.1 * 2 * 5**0.5,
    }
    for name, area in areas.items():
        assert wing.control_surface_area(by_name=name) == pytest.approx(2 * area)
    assert wing.control_surface_area() == pytest.approx(2 * sum(areas.values()))
    assert wing.control_surface_area("aileron", type="xy") == pytest.approx(
        2 * 0.25 * 2 * 2
    )
    # The planes by either name, as for a fuselage; a name that the wing lacks raises, as for the airplane (before, it
    # gave 0 here, and `set_control_surface_deflections()` left all as they were)
    assert wing.control_surface_area("aileron", type="XY") == wing.control_surface_area("aileron", type="top")
    assert [wing.area(p) for p in ("XZ", "xz", "side")] == pytest.approx([2 * 2 * 2] * 3)
    assert wing.span("YZ") == wing.span() and wing.span("XY") == wing.span("top")
    for call in (lambda: wing.area("front"), lambda: wing.span("planform")):  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match=r"must be one of \(.*'XY'.*\), not"):
            call()
    for call in (
        lambda: wing.control_surface_area(by_name="ailerons"),
        lambda: wing.set_control_surface_deflections(deflections_deg={"aileron": 5, "ailerons": 5}),
    ):
        with pytest.raises(ValueError, match="no control surface with the name 'ailerons'. It has: 'flap', 'aileron', 'slat'"):
            call()
    assert wing.xsecs[1].control_surfaces[0].deflection_deg == 0  # Nothing set


def test_control_surface_names_are_unique():
    """A flap that spans two sections is one control surface."""
    wing = make_simple_wing(*[([0, y, 0], 1) for y in range(4)])
    for xsec, name in zip(wing.xsecs, ["flap", "flap", "aileron"]):
        xsec.control_surfaces = [ControlSurface(name=name)]
    assert wing.get_control_surface_names() == ["flap", "aileron"]


def test_control_surface_deflection_limits(tmp_path):
    """The limits of a control surface's travel: known or None, checked where they are numbers, kept by copies and
    files (and files without them load), and a deflection outside them raises nothing."""
    assert ControlSurface("flap").deflection_limits_deg is None
    aileron = ControlSurface("aileron", symmetric=False, deflection_limits_deg=(-25, 15))
    assert aileron.deflection_limits_deg == (-25, 15) and "deflection_limits_deg=(-25, 15)" in repr(aileron)
    for wrong, error in [((15, -25), ValueError), ((5, 5), ValueError), (20, TypeError), ((-5, "20"), TypeError)]:
        with pytest.raises(error, match="deflection_limits_deg"):
            ControlSurface(deflection_limits_deg=wrong)  # ty: ignore[invalid-argument-type]
    opti = asb.Opti()
    up = opti.variable(init_guess=20)
    limits = ControlSurface(deflection_limits_deg=(-up, up)).deflection_limits_deg
    assert limits is not None and limits[1] is up

    wing = make_simple_wing(([0, 0, 0], 1), ([0, 1, 0], 1), symmetric=True)
    wing.xsecs[0].control_surfaces = [aileron, ControlSurface("flap")]
    airplane = asb.Airplane(wings=[wing])
    copy = airplane.copy()
    assert copy.wings[0].xsecs[0].control_surfaces[0].deflection_limits_deg == (-25, 15)
    airplane.save(tmp_path / "limits.asb", verbose=False)
    text = (tmp_path / "limits.asb").read_text()
    assert text.count("deflection_limits_deg") == 1  # Not for the flap, whose limits are not known
    loaded = asb.load(tmp_path / "limits.asb", verbose=False)
    assert loaded == airplane
    del loaded.parts[0].xsecs[0].control_surfaces[0].__dict__["deflection_limits_deg"]  # As in files of before
    loaded.save(tmp_path / "older.asb", verbose=False)
    assert asb.load(tmp_path / "older.asb", verbose=False).wings[0].xsecs[0].control_surfaces[0].deflection_limits_deg is None

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        deflected = airplane.with_control_deflections(deflections_deg={"aileron": 40})
    assert deflected.wings[0].xsecs[0].control_surfaces[0].deflection_deg == 40


def test_wing_without_span():
    with pytest.raises(ValueError, match="no span"):
        make_simple_wing(([0, 0, 0], 1), ([1, 0, 0], 1)).span()
    empty = Wing(xsecs=[])
    assert empty.span() == empty.area() == 0


def test_deprecated_xyz_le_of_wings():
    with pytest.warns(DeprecationWarning, match="until version 6.*translate") as record:
        wing = make_simple_wing(([1, 0, 0], 1), ([1, 1, 0], 1), xyz_le=[1, 2, 3])
    assert record[0].filename == __file__  # `make_simple_wing()` in this file
    assert wing.xsecs[1].xyz_le == pytest.approx([2, 3, 3])


@pytest.mark.parametrize(
    "Analysis", [asb.VortexLatticeMethod, asb.LiftingLine, asb.NonlinearLiftingLine]
)
@pytest.mark.parametrize("spanwise_resolution", [1, 4])
def test_analyses_name_a_wing_without_cross_sections(Analysis, spanwise_resolution):
    wing = make_simple_wing(([0, 0, 0], 1), ([0, 1, 0], 1))
    airplane = asb.Airplane(wings=[wing, Wing(name="Empty", xsecs=[])])
    with pytest.raises(ValueError, match="Wing 'Empty' has no cross-sections"):
        Analysis(
            airplane,
            asb.OperatingPoint(velocity=20, alpha_deg=3),
            spanwise_resolution=spanwise_resolution,
        ).run()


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
        for angle in ("mean_sweep_angle_deg", "mean_dihedral_angle_deg"):
            assert getattr(wing, angle)() == pytest.approx(
                getattr(reference, angle)(), abs=1e-9
            )


def glider_wing(root_twist: float = 2.0, symmetric: bool = True) -> Wing:
    """A glider's wing with 5 degrees of dihedral, root twist and washout, as one half or from tip to tip."""
    airfoil = Airfoil("sd7037")
    half = [([0, 0, 0], 0.25, root_twist), ([0.016, 0.9, 0.079], 0.22, 1), ([0.079, 1.5, 0.131], 0.12, -1)]
    if not symmetric:
        half = [([x, -y, z], c, t) for (x, y, z), c, t in half[:0:-1]] + half
    return Wing(
        symmetric=symmetric,
        xsecs=[WingXSec(xyz, chord, twist_deg=twist, airfoil=airfoil) for xyz, chord, twist in half],
    )


def test_halves_of_a_symmetric_wing_meet_at_the_root():
    """
    The skin of a symmetric wing is cut at its root by the plane of symmetry, along the first section's span, so that
    the halves meet there, also with dihedral and root twist; the twist keeps its meaning. Without root twist, it is
    the wing drawn from tip to tip.
    """

    def mesh_volume(wing):  # Exact for the quads of the mesh (bilinear patches): the mean of both triangulations
        points, faces = wing.mesh_body(chordwise_resolution=200)
        a, b, c, d = (points[faces[:, i]] for i in range(4))
        return sum(np.sum(p * np.cross(q, r)) for p, q, r in ((a, b, d), (b, c, d), (a, b, c), (a, c, d))) / 12

    wing = glider_wing()
    points, _ = wing.mesh_body(mesh_symmetric=False)
    root = points[:: len(wing.xsecs)]  # The first cross-section's points
    assert root[:, 1] == pytest.approx(0, abs=1e-15)
    assert wing._compute_frames()[1][0] == pytest.approx([0, np.cosd(5.0), np.sind(5.0)], abs=1e-3)
    ### A V-tail of a cambered airfoil: the cut changes its volume by 1%, which `volume()` has, too
    v_tail = Wing(
        symmetric=True,
        xsecs=[
            WingXSec([0, 0, 0], 0.5, twist_deg=-2, airfoil=Airfoil("naca4412")),
            WingXSec([0.1, 0.82, 0.82 * np.tand(35.0)], 0.3, twist_deg=-2, airfoil=Airfoil("naca4412")),
        ],
    )
    assert v_tail.volume() == pytest.approx(mesh_volume(v_tail), rel=1e-4)

    flat, tip_to_tip = glider_wing(root_twist=0), glider_wing(root_twist=0, symmetric=False)
    assert mesh_volume(flat) == pytest.approx(mesh_volume(tip_to_tip), rel=1e-13)
    ### `volume()` is that of the skin exactly, with its kinks and twist, as the integrals of `mass_properties()`
    assert flat.volume() == pytest.approx(tip_to_tip.volume(), rel=1e-13)
    assert wing.volume() == pytest.approx(wing.mass_properties(density=1).mass, rel=1e-13)
    near_root = np.random.default_rng(0).uniform([-0.01, -0.01, -0.03], [0.26, 0.01, 0.03], (200, 3))
    assert flat.signed_distance(near_root) == pytest.approx(tip_to_tip.signed_distance(near_root), abs=1e-12)


def test_root_cut_leaves_the_analyses_as_they_are(monkeypatch):
    """The cut at the root of a symmetric wing is in its skin only: the analyses don't see it."""
    airplane = asb.Airplane(wings=[glider_wing()], s_ref=0.6, c_ref=0.2, b_ref=3)
    op_point = asb.OperatingPoint(velocity=15, alpha_deg=4, beta_deg=2)
    results = []
    for cut in (True, False):
        if not cut:
            monkeypatch.setattr(Wing, "_root_cut", lambda self: None)
        results.append(
            [
                asb.VortexLatticeMethod(airplane, op_point).run(),
                asb.AeroBuildup(airplane, op_point).run(),
            ]
        )
    for with_cut, without in zip(*results):
        for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
            assert with_cut[key] == without[key]


def test_folds_beside_a_sharp_kink():
    """
    A winglet whose transition section is shorter than the airfoil's half thickness folds the skin over: volumes and
    closed surfaces would be wrong, so they raise; meshes and signed distances warn. The sample airplanes don't fold.
    """

    def winglet(transition):  # Cant 80 degrees, in two kinks of 40 around the transition
        xsecs = [([0, 0, 0], 1.0, 0), ([0.26, 3, 0.16], 0.8, -1)]
        for length, angle in ((transition, 43), (0.6, 83)):
            (x, y, z), chord, twist = xsecs[-1]
            xsecs.append(([x + 0.4 * length, y + length * np.cosd(angle), z + length * np.sind(angle)], chord - 0.2, -2))
        return Wing(
            name="winglet",
            symmetric=True,
            xsecs=[WingXSec(xyz, chord, twist_deg=twist, airfoil=Airfoil("naca2412")) for xyz, chord, twist in xsecs],
        )

    folded = winglet(0.02)
    with pytest.raises(ValueError, match=r"wing 'winglet' folds over in section 1 \(between cross-sections 1 and 2\)"):
        folded.volume()
    with pytest.raises(ValueError, match="Make the section longer than about"):
        with pytest.warns(UserWarning, match="folds over"):  # Of its mesh, for the size of the triangles
            asb.Airplane(wings=[folded]).closed_surface(triangles=2000)
    with pytest.warns(UserWarning, match="folds over in section 1 "):
        folded.mesh_body()
    with pytest.warns(UserWarning, match="sign of its signed distances is undefined"):
        folded.signed_distance(np.array([[0.5, 1, 0]]))
    folded.loft = "smooth"  # Its bend and the cure named in its own sections, not the length of a piece
    with pytest.raises(ValueError, match=r"smooth wing 'winglet' folds over in section \d .* turns there by .* `crease=True`"):
        folded.volume()

    ### A section to a pointed tip is checked, too, though its plane there has no normal (and a cone does not fold)
    from aerosandbox.geometry._common import stack_attribute
    from aerosandbox.geometry.wing import _fold_margins

    pointed = winglet(0.1)
    pointed.xsecs[-1].chord = 0.0
    xyz_le, xg, _, zg = pointed._skin_frames()
    directions, has_span = pointed._get_span_directions()
    margins = _fold_margins(
        has_span, xyz_le, xg, zg, directions, stack_attribute(pointed.xsecs, "chord"), pointed._outline_coordinates()
    )
    assert np.all(np.isfinite(margins)) and np.all(margins > 0)

    ### The cheap test that spares most wings the margins passes no section that folds
    from aerosandbox.geometry.wing import _cannot_fold

    for wing, folds in ((winglet(0.02), [False, True, False]), (winglet(0.1), [False, False, False])):
        xyz_le, xg, _, zg = wing._skin_frames()
        directions, has_span = wing._get_span_directions()
        args = (has_span, xyz_le, xg, zg, directions, stack_attribute(wing.xsecs, "chord"), wing._outline_coordinates())
        assert list(_fold_margins(*args) <= 0) == folds
        assert not np.any(_cannot_fold(*args) & np.array(folds))
    assert np.all(_cannot_fold(*args))  # The unfolded winglet: no margins needed

    ### Decided at the initial guess of an optimization
    opti = asb.Opti()
    with pytest.raises(ValueError, match="section 1 "):
        winglet(opti.variable(init_guess=0.02, lower=0.01)).volume()
    winglet(opti.variable(init_guess=0.2, lower=0.01)).volume()

    from pathlib import Path

    samples = Path(__file__).parent / "sample_airplanes"
    with warnings.catch_warnings(action="ignore"):  # Of the readers
        airplanes = [asb.Airplane.from_AVL(samples / "trainer.avl"), asb.Airplane.from_XFLR5(samples / "glider.xml")]
    with warnings.catch_warnings(action="error"):
        for wing in [winglet(0.1)] + [wing for airplane in airplanes for wing in airplane.wings]:
            wing.volume()
            wing.mesh_body()


def test_kept_points_stay_bounded():
    """The points and factors of airfoils kept for `volume()` and `mesh_body()` stay few, however many airfoils pass."""
    from aerosandbox.geometry import wing as module

    for i in range(module._CACHE_SIZE + 40):
        airfoil = asb.KulfanAirfoil(lower_weights=-0.1 * np.ones(8), upper_weights=(0.2 + 1e-4 * i) * np.ones(8))
        xsecs = [WingXSec([0, 0, 0], 1, airfoil=airfoil), WingXSec([0.2, 2, 0.2], 0.5, airfoil=airfoil)]
        wing = Wing(symmetric=True, xsecs=xsecs)
        wing.mesh_body(chordwise_resolution=4) if i % 2 else wing.volume()
    assert len(module._CACHE) <= module._CACHE_SIZE
    assert len(module._MOMENTS) <= module._CACHE_SIZE


def test_volume_in_an_opti_takes_few_steps():
    """In an `Opti`, the exact volume of a straight loft is a small graph (36 nodes here; it was 111), which the
    solver's translation and setup cost, whatever the numbers of points and sections; and it is that of numbers."""

    def make_wing(chords):
        xsecs = [WingXSec([0.01 * i, y, 0.02 * i], chords[i], airfoil=Airfoil("naca2412"), twist_deg=1 - i)
                 for i, y in enumerate([0, 0.3, 0.6])]
        return Wing(symmetric=True, xsecs=xsecs)

    chords = cas.MX.sym("chords", 3)
    volume = cas.Function("volume", [chords], [to_casadi(make_wing(from_casadi(chords, [0.1, 0.08, 0.05])).volume())])
    assert volume.n_nodes() <= 50
    assert float(volume([0.1, 0.08, 0.05])) == pytest.approx(make_wing([0.1, 0.08, 0.05]).volume(), rel=1e-15)


def test_kept_skin_geometry_follows_changes_in_place():
    """The frames that a wing of numbers keeps (`_skin_geometry()`) follow its numbers, changed in place after
    `volume()`: its volume and mass properties are those of a fresh wing, computed with nothing kept."""
    from aerosandbox.geometry import wing as module

    def make_wing():
        return Wing(symmetric=True, xsecs=[
            WingXSec([0, 0, 0], 1.0, twist_deg=2, airfoil=Airfoil("naca2412")),
            WingXSec([0.1, 1, 0.1], 0.6, airfoil=Airfoil("e423")),
            WingXSec([0.3, 2, 0.3], 0.4, twist_deg=-2, airfoil=Airfoil("naca2412")),
        ])

    def results(wing):
        m = wing.mass_properties(density=1, areal_density=0.1)
        return [wing.volume(), m.mass, m.x_cg, m.z_cg, m.Ixx, m.Iyy, m.Izz, m.Ixz]

    changes = {
        "chord": lambda w: setattr(w.xsecs[1], "chord", 0.3),
        "twist": lambda w: setattr(w.xsecs[2], "twist_deg", 5.0),
        "xyz_le": lambda w: w.xsecs[1].xyz_le.__setitem__(2, 0.4),
        "airfoil": lambda w: setattr(w.xsecs[0], "airfoil", Airfoil("naca0012")),
        "append": lambda w: w.xsecs.append(WingXSec([0.4, 2.5, 0.5], 0.2, airfoil=Airfoil("naca2412"))),
    }
    for name, change in changes.items():
        wing = make_wing()
        results(wing), results(wing)  # Kept
        change(wing)
        changed = results(wing)
        module._CACHE.clear(), module._MOMENTS.clear()
        fresh = make_wing()
        change(fresh)
        assert changed == pytest.approx(results(fresh), rel=1e-14), name


def test_a_sweep_of_new_numbers_keeps_the_factors_of_the_airfoils(monkeypatch):
    """A sweep that gives a wing new numbers on each call (as SciPy or a Monte Carlo run does) computes the factors of
    its airfoils' points once, however many calls (more than `_CACHE_SIZE`)."""
    from aerosandbox.geometry import wing as module

    airfoils = asb.Airfoil("naca2412").repanel(100), asb.Airfoil("e423").repanel(100)
    xsecs = [WingXSec([0.02 * i, y, 0.03 * i], 1 - 0.2 * i, airfoil=airfoils[i % 2]) for i, y in enumerate([0, 1, 2])]
    wing = Wing(symmetric=True, xsecs=xsecs)
    wing.volume()
    kept = []
    keep = module._keep
    monkeypatch.setattr(module, "_keep", lambda key, value: kept.append(key) or keep(key, value))
    for k in range(1000):
        wing.xsecs[0].chord = 1 + 1e-9 * (k + 1)
        wing.volume()
    assert kept == []


def _hard_wings() -> dict:
    """Wings of numbers whose frames are hard cases: root cuts, steps, zero chords, folds, vertical, smooth, float32."""
    af, thin = Airfoil("naca2412"), Airfoil("naca0010")

    def wing(rows, symmetric=True, **kwargs):  # Rows of (xyz_le, chord, twist, airfoil)
        return Wing(name="w", symmetric=symmetric, xsecs=[
            WingXSec(xyz, chord, twist_deg=twist, airfoil=airfoil) for xyz, chord, twist, airfoil in rows
        ], **kwargs)

    tapered = [([0.05 * i**1.5, y, 0.04 * i], 1 - 0.25 * i, 3 - 2 * i, af if i < 2 else Airfoil("e423"))
               for i, y in enumerate([0, 1, 1.8, 2.4])]
    fold = [([0, 0, 0], 1.0, 0, af), ([0.26, 3, 0.16], 0.8, -1, af)]
    for length, angle in ((0.02, 43), (0.6, 83)):  # As in `test_folds_beside_a_sharp_kink()`
        (x, y, z), chord, *_ = fold[-1]
        fold.append(([x + 0.4 * length, y + length * np.cosd(angle), z + length * np.sind(angle)], chord - 0.2, -2, af))
    vertical = [([0, 0, 0], 0.4, 0, thin), ([0.2, 0, 0.6], 0.2, 1, thin)]
    f32 = np.float32
    return {
        "twisted, tapered, two airfoils": wing(tapered),
        "tip first": wing(tapered[::-1]),
        "left, with dihedral": wing([([0, 0, 0], 0.5, 3, af), ([0.1, -1, 0.2], 0.25, 0, af)]),
        "root off the plane": wing([([0, 0.3, 0], 0.5, 0, af), ([0.1, 1, 0.1], 0.25, -2, af)]),
        "root near the plane": wing([([0, 1e-4, 0], 0.5, 1, af), ([0.1, 1, 0.1], 0.25, -2, af)]),
        "step at the root": wing([([0, 0, 0], 0.6, 1, af), ([0, 0, 0], 0.5, 1, af), ([0.1, 1, 0.1], 0.3, 0, af)]),
        "zero-chord tips": wing([([0, -1, 0], 0, 0, af), ([0, 0, 0], 0.5, 2, af), ([0.2, 1, 0], 0, 0, af)], False),
        "zero-chord tip": wing([([0, 0, 0], 0.5, 0, af), ([0.3, 1, 0.1], 0.0, 0, af)]),
        "vertical": wing(vertical, False),
        "vertical, symmetric": wing(vertical),
        "fold": wing(fold),
        "smooth": wing(tapered, loft="smooth"),
        "float32": wing([(np.array(xyz, dtype=f32), f32(c), f32(t), a) for xyz, c, t, a in tapered]),
    }


def test_frames_of_numbers_are_those_of_the_general_path(monkeypatch):
    """A wing of numbers computes its directions, frames and root cut at once (`_frames_of_numbers()`): to the bit the
    numbers of the general path (of unknowns, tensors), on hard cases (and the bodies of `_get_bodies()`, whose middle
    is cut), and so the same volumes, mass properties, fold checks and analyses."""
    from aerosandbox.geometry import wing as module

    wings = _hard_wings()
    for name, wing in list(wings.items()):
        if name not in ("smooth", "fold"):
            wings.update({f"{name}, body {i}": body for i, body in enumerate(wing._get_bodies())})
    airplane = asb.Airplane(wings=[
        wings["twisted, tapered, two airfoils"], wings["tip first"].translate([4, 0, 0.3]), wings["vertical"].translate([4, 0, 0.3])
    ])
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=3, beta_deg=2)

    def flat(value) -> list:  # Arrays, by their dtypes and bits
        if isinstance(value, (tuple, list)):
            return [x for v in value for x in flat(v)]
        if isinstance(value, dict):
            return [x for k in sorted(value) for x in [k, *flat(value[k])]]
        if isinstance(value, str):
            return [value]
        value = np.asarray(value)
        return [value.dtype.str if value.dtype == object else (value.dtype.str, value.shape, value.tobytes())]

    def results() -> dict:
        out = {}
        for name, wing in wings.items():
            for what, f in {
                "geometry": lambda: wing._skin_geometry()[:3],
                "frames": wing._compute_frames,
                "points": lambda: wing._compute_points(0.25),
                "volume": wing.volume,
                "mass": lambda: [getattr(wing.mass_properties(density=1, areal_density=0.1), k)
                                 for k in ("mass", "x_cg", "y_cg", "z_cg", "Ixx", "Iyy", "Izz", "Ixy", "Iyz", "Ixz")],
            }.items():
                module._CACHE.clear(), module._MOMENTS.clear()  # Computed, not kept
                try:
                    out[name, what] = flat(f())
                except ValueError as e:  # The fold
                    out[name, what] = [str(e)]
        out["VLM"] = flat(asb.VortexLatticeMethod(airplane, op_point, spanwise_resolution=2, chordwise_resolution=3).run())
        out["AeroBuildup"] = flat(asb.AeroBuildup(airplane, op_point).run())
        out["LiftingLine"] = flat(asb.LiftingLine(airplane, op_point, spanwise_resolution=2).run())
        return out

    used = []
    fast = Wing._frames_of_numbers
    monkeypatch.setattr(Wing, "_frames_of_numbers", lambda *args: used.append(fast(*args)) or used[-1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        numbers = results()
        monkeypatch.setattr(Wing, "_frames_of_numbers", lambda *args: None)  # The general path
        general = results()
    assert sum(x is not None for x in used) > 100
    assert ["folds over in section 1" in x for x in numbers["fold", "volume"]] == [True]
    for key in general:
        assert numbers[key] == general[key], key


def test_frames_of_numbers_are_those_of_an_opti_at_its_solution():
    """The frames of a wing of numbers (`_frames_of_numbers()`) are those of the same wing of unknowns of an `Opti`, at
    its solution: chords, twists and a dihedral, of a wing whose root is cut."""
    opti = asb.Opti()
    chords = opti.variable(init_guess=[1, 0.7, 0.4], lower=0.1)
    twists = opti.variable(init_guess=[2, 0, -2])
    tip = opti.variable(init_guess=0.3)

    def make_wing(chords, twists, tip):
        return Wing(symmetric=True, xsecs=[
            WingXSec([0.05 * i, y, tip * i / 2], chords[i], twist_deg=twists[i], airfoil=Airfoil("naca2412"))
            for i, y in enumerate([0, 1, 2])
        ])

    wing = make_wing(chords, twists, tip)
    volume = wing.volume()
    (directions, _), frames, skin, _ = wing._skin_geometry()
    opti.subject_to(volume >= 0.15)
    opti.minimize(np.sum(chords**2) + np.sum((twists - 1) ** 2) + (tip - 0.5) ** 2)
    sol = opti.solve(verbose=False)
    numbers = make_wing(sol(chords), sol(twists), float(sol(tip)))
    (directions_n, _), frames_n, skin_n, _ = numbers._skin_geometry()
    assert numbers.volume() == pytest.approx(sol(volume), rel=1e-13)
    for unknowns, values in zip([directions, *frames, *skin], [directions_n, *frames_n, *skin_n]):
        assert np.asarray(values) == pytest.approx(np.asarray(sol(unknowns)), rel=1e-13, abs=1e-15)
    assert np.asarray(numbers._compute_frames()) == pytest.approx(np.asarray([sol(x) for x in wing._compute_frames()]),
                                                                  rel=1e-13, abs=1e-15)


def test_sweep_of_wings_that_are_not_symmetric():
    def get_sweep(*points):
        return asb.Wing(
            xsecs=[asb.WingXSec(xyz_le=xyz, chord=1) for xyz in points]
        ).mean_sweep_angle_deg()

    assert get_sweep([0, 0, 0], [1, 0, 1]) == pytest.approx(45)  # A fin
    assert get_sweep([0, -1, 0], [1, -2, 0]) == pytest.approx(45)  # A left half
    assert get_sweep([0, -2, 0], [4, 2, 0]) == pytest.approx(45)  # An oblique wing
    assert get_sweep([1, -1, 0], [0, 0, 0], [0, 1, 0]) == pytest.approx(22.5)


@pytest.mark.parametrize("init_guess", [[0, 1, 2], [-1, 0, 1], [0, 0, 0]])
def test_halves_of_a_wing_come_from_the_initial_guess(init_guess):
    """
    Whether a wing runs from one side of the airplane to the other is decided at the initial guess, and holds while the
    optimizer moves the geometry, so that the results do not jump (Peter Sharpe's rule, 2026-12-27). The y coordinates
    are a single vector, whose elements can have different signs.
    """

    def make_wing(y):
        return asb.Wing(
            xsecs=[
                WingXSec(xyz_le=[x, y[i], 0], chord=chord, twist_deg=2)
                for i, (x, chord) in enumerate([(1, 0.5), (0, 1.5), (1, 0.5)])
            ]
        )

    def analyze(y):
        wing = make_wing(y)
        aero = asb.AeroBuildup(
            asb.Airplane(wings=[wing], s_ref=10, c_ref=1, b_ref=10),
            asb.OperatingPoint(velocity=40, alpha_deg=8),
            model_size="xsmall",
        ).run()
        return np.array([wing.taper_ratio(), aero["CL"], aero["CD"], aero["Cm"]])

    opti = asb.Opti()
    y = opti.variable(init_guess=init_guess)
    crosses = init_guess[0] * init_guess[-1] < 0
    assert make_wing(y)._has_two_halves() is crosses
    results = analyze(y)
    solution = np.array([-4.0, 0, 4])
    opti.subject_to(y == solution)
    opti.minimize(np.sum(y))
    if crosses:
        sol = opti.solve(verbose=False)
    else:  # The solution crosses y = 0, so the `Opti` warns that the choice at the solution is another one
        with pytest.warns(UserWarning, match="runs from one side of the airplane to the other"):
            sol = opti.solve(verbose=False)
    if crosses:
        assert sol(results) == pytest.approx(analyze(solution), rel=1e-6)
    else:  # One half, from the first cross-section to the last
        assert sol(results)[0] == pytest.approx(1)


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


@pytest.mark.parametrize("loft", ["straight", "smooth"])
@pytest.mark.parametrize("renamed", [False, True])
def test_subdivided_tensors_keep_an_airfoil_that_two_cross_sections_share(loft, renamed):
    """
    A tree gives each cross-section its own copy of the tensors of one airfoil: the loft between them keeps its points,
    as with numbers. So it does between airfoils of the same points and different names.
    """
    torch = pytest.importorskip("torch")
    from torch.utils import _pytree as tree

    wing = elliptic_wing(loft, n=3)
    airfoil = wing.xsecs[0].airfoil
    points = airfoil.coordinates
    assert points is not None
    for xsec in wing.xsecs:
        xsec.airfoil = airfoil
    if renamed:
        wing.xsecs[1].airfoil = Airfoil("tip", coordinates=points.copy())
    tensors = tree.tree_map(lambda x: torch.tensor(x, dtype=torch.float64, requires_grad=True), wing)
    for numbers, xsec in zip(wing.subdivide_sections(3).xsecs, tensors.subdivide_sections(3).xsecs):
        expected = numbers.airfoil.coordinates
        assert expected is not None and np.array_equal(expected, points)
        assert np.array_equal(xsec.airfoil.coordinates.detach().numpy(), points)


def test_airfoil_between_two_chords_of_zero_in_single_precision():
    """
    Between two cross-sections of no chord, in float32, the airfoil is the blend of equal chords, as the ruled surface has
    it in the limit: it was 0 / 0, since the floor of 1e-100 is 0 there. So is the superellipse between two fuselage
    sections of no size.
    """
    torch = pytest.importorskip("torch")
    from aerosandbox.aerodynamics.aero_3D.airfoil_stack import _get_airfoil_between
    from aerosandbox.geometry.wing import _get_airfoil_of_loft

    zero = torch.tensor(0.0)
    a, b = (asb.WingXSec(chord=zero, airfoil=asb.Airfoil(name)) for name in ("naca0012", "naca4412"))
    for get_airfoil in (_get_airfoil_of_loft, _get_airfoil_between):
        fraction = get_airfoil(a, b, 0.25)._blend_fraction
        assert fraction.dtype == torch.float32 and float(fraction) == 0.25

    xsecs = [asb.FuselageXSec(xyz_c=[x, 0, 0], width=zero, height=zero, shape=s) for x, s in ((0, 2), (1, 4))]
    shapes = [xsec.shape for xsec in asb.Fuselage(xsecs=xsecs).subdivide_sections(2).xsecs]
    assert np.all(np.isfinite([float(s) for s in shapes]))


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
            [
                wing.mean_sweep_angle_deg(),
                wing.taper_ratio(),
                wing.mean_dihedral_angle_deg(),
            ]
        )

    for ends in [(-1, 1), (0.5, 1)]:  # In the second case, all of it is on one side
        symbolic = get_values(*[span / 2 * end for end in ends])
        assert opti.value(symbolic, opti.initial()) == pytest.approx(
            np.array(get_values(*[2 * end for end in ends]), dtype=float), abs=1e-9
        )


def test_root_of_a_wing_from_tip_to_tip_is_smooth_where_a_cross_section_crosses_the_plane():
    """
    In an optimization, the section in which each half reaches the XZ plane is held from the initial guess, and the root
    interpolated within it: no kink where a cross-section passes y = 0, and no jump where a chord step on the plane moves
    off it. Where the chord steps on the plane, each half has its own root.
    """

    airfoil = Airfoil("naca0012")

    def make_wing(y, chords):
        return asb.Wing(xsecs=[WingXSec(xyz_le=[0, yi, 0], chord=c, airfoil=airfoil) for yi, c in zip(y, chords)])

    step = make_wing([-1, 0, 0, 1], [1, 0.8, 0.5, 0.4])
    assert [(float(r), float(t)) for r, t in step._get_roots_and_tips(np.array([1, 0.8, 0.5, 0.4]))] == [
        (0.8, 1),
        (0.5, 0.4),
    ]
    for y, chords in [(lambda p: [-1, p, 1], [1, 0.8, 0.4]), (lambda p: [-1, 0, p, 1], [1, 0.8, 0.5, 0.4])]:
        opti = asb.Opti()
        p = opti.parameter(0)
        taper = make_wing(y(p), chords).taper_ratio()

        def at(value):
            opti.set_value(p, value)
            return opti.value(taper)

        h = 1e-6
        assert (at(h) - at(0)) / h == pytest.approx((at(0) - at(-h)) / h, abs=1e-5)


@pytest.mark.parametrize("n", [2, 3, 4, 6])
def test_unknown_sizes_with_any_number_of_cross_sections(n):
    """
    The geometry is computed on arrays over the cross-sections. An `Opti` refuses an array of shape (n, 1) with one of
    shape (n,), so no number of cross-sections may equal that of [x, y, z], or that of the points along the chord.
    """

    def get_results(size):
        wing = make_simple_wing(
            *[([0.1 * i, size * i, 0.05 * i**2], size / (i + 1)) for i in range(n)],
            symmetric=True,
        )
        wing.xsecs[0].control_surfaces = [ControlSurface(deflection_deg=5)]
        airplane = asb.Airplane(wings=[wing])
        op_point = asb.OperatingPoint(velocity=np.array([10, 20, 30]), alpha_deg=3)
        return [
            wing.aerodynamic_center(),
            wing.volume(),
            wing.mesh_thin_surface(chordwise_resolution=n - 1)[0],
            wing.mesh_body(chordwise_resolution=2)[0],
            wing.mesh_line(0.3),
            asb.AeroBuildup(airplane, op_point).run()["CL"],
        ]

    size = asb.Opti().variable(init_guess=1.5)
    for symbolic, expected in zip(get_results(size), get_results(1.5)):
        assert np.get_value(symbolic) == pytest.approx(np.array(expected), abs=1e-9)


@pytest.mark.parametrize(
    "name, shape", [("chord", r"\(3,\)"), ("twist_deg", r"\(1,\)")]
)
@pytest.mark.parametrize(
    "analysis", [asb.AeroBuildup, asb.VortexLatticeMethod, asb.LiftingLine]
)
def test_sizes_that_are_vectors_raise(name, shape, analysis):
    """The points of an analysis can be vectors, but an airplane has one size."""
    wing = make_simple_wing(([0, 0, 0], 1), ([0, 3, 0], 1))
    setattr(wing.xsecs[1], name, np.ones(3 if name == "chord" else 1))
    airplane = asb.Airplane(wings=[wing], s_ref=3, c_ref=1, b_ref=3)
    with pytest.raises(ValueError, match=rf"xsecs\[1\]\.{name}` has the shape {shape}"):
        analysis(airplane, asb.OperatingPoint(velocity=10)).run()


def test_stack_attribute_joins_in_one_call_with_the_same_result(request):
    """
    `stack_attribute()` joins the values of all cross-sections in one call where it can. Its result, or its error, is
    that of checking each cross-section on its own, bit for bit: for numbers, lists of 3-vectors, batches whose
    cross-sections differ in shape, variables of an `Opti` among numbers, and tensors of PyTorch and arrays of JAX,
    also under `vmap()`.
    """
    from types import SimpleNamespace

    import numpy as onp

    from aerosandbox.geometry._common import (
        _stack_attribute_one_by_one,
        stack_attribute,
    )

    def sections(name, values):
        return [SimpleNamespace(**{name: value}) for value in values]

    def both(name, values):
        """The results of both ways, or their errors."""
        results = []
        for stack in (stack_attribute, _stack_attribute_one_by_one):
            try:
                results.append(stack(sections(name, values), name))
            except ValueError as error:
                results.append(str(error))
        return results

    def assert_same(name, values, equal):
        fast, one_by_one = both(name, values)
        assert type(fast) is type(one_by_one)
        if isinstance(fast, str):
            assert fast == one_by_one
        else:
            assert np.shape(fast) == np.shape(one_by_one)
            assert equal(fast, one_by_one)

    def numpy_equal(a, b):
        return a.dtype == b.dtype and onp.array_equal(a, b)

    ones = onp.ones(4)
    cases = [
        ("chord", [1.0, 2, onp.float32(3.0)]),
        ("chord", [1.0, ones]),  # A batch of sizes in one cross-section only
        ("chord", [ones, ones]),
        ("chord", [onp.ones(1), 1.0]),
        ("chord", [onp.ones(1)]),
        ("xyz_le", [[0, 1, 2], (3.0, 4, 5), onp.array([6, 7, 8.0])]),
        ("xyz_le", [[0, 1, 2], onp.zeros((4, 3))]),
        ("xyz_le", [[0, 1], [0, 1, 2]]),
        ("xyz_le", [onp.zeros((1, 3))]),
    ]
    for name, values in cases:
        assert_same(name, values, numpy_equal)
    assert isinstance(both("chord", [1.0, ones])[0], str)

    opti = asb.Opti()
    x = opti.variable(init_guess=2.0)
    v = opti.variable(init_guess=onp.array([1.0, 2.0, 3.0]))

    def unknowns_equal(a, b):
        return str(opti.casadi(a)) == str(opti.casadi(b)) and onp.array_equal(
            np.get_value(a), np.get_value(b)
        )

    for name, values in [
        ("chord", [1.0, x, 3]),
        ("chord", [x, x]),
        ("chord", [x, ones]),
        ("chord", [v, 1.0]),
        ("xyz_le", [[0, x, 0], onp.array([1.0, 2, 3])]),
        ("xyz_le", [v, [1, 2, 3]]),
        ("xyz_le", [v, onp.zeros((4, 3))]),
    ]:
        assert_same(name, values, unknowns_equal)

    torch = pytest.importorskip("torch")
    t = torch.tensor(2.0, dtype=torch.float64)
    for name, values in [
        ("chord", [1.0, t, torch.tensor(3.0, dtype=torch.float64)]),
        ("chord", [t, torch.ones(4, dtype=torch.float64)]),
        ("xyz_le", [[0.0, t, 0.0], torch.tensor([1.0, 2, 3], dtype=torch.float64)]),
    ]:
        assert_same(name, values, torch.equal)

    def both_ways(c):
        return tuple(
            stack(sections(name, values), name)
            for name, values in [("chord", [c, 2.0, 2 * c]), ("xyz_le", [[0.0, c, 0.0], [1.0, 2.0, 3.0]])]
            for stack in (stack_attribute, _stack_attribute_one_by_one)
        )

    batch = torch.vmap(both_ways)(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    assert torch.equal(batch[0], batch[1]) and torch.equal(batch[2], batch[3])

    jax = pytest.importorskip("jax")
    request.getfixturevalue("jax_with_double_precision")
    jnp = jax.numpy

    def jax_equal(a, b):
        return a.dtype == b.dtype and bool(jnp.array_equal(a, b))

    j = jnp.array(2.0)
    for name, values in [
        ("chord", [1.0, j, jnp.array(3.0)]),
        ("chord", [j, jnp.ones(4)]),
        ("xyz_le", [[0.0, j, 0.0], jnp.array([1.0, 2, 3])]),
    ]:
        assert_same(name, values, jax_equal)
    batch = jax.vmap(both_ways)(jnp.array([1.0, 2.0, 3.0]))
    assert jax_equal(batch[0], batch[1]) and jax_equal(batch[2], batch[3])


##### Smooth lofts


def test_curve_of_a_smooth_loft():
    """
    The weights of the curve: 1 and 0 at the sections, a sum of 1, C1 inside, the direction of a straight interval at
    a crease next to it (G1), quadratic data reproduced exactly on even knots, also at the ends, and for any spacing,
    also steps, a curve within (3 + sqrt(2)) / 8 of the range of the 4 sections' values from the straight line.
    """
    from aerosandbox.geometry._loft import curved_intervals, weights, blend

    def value(h, curved, q, i, u, derivative=False):  # From the knot lengths h
        return blend(weights([x**2 for x in h], curved, i, u, derivative), q)

    h = [1.0, 0.5, 2.0, 1.5]
    q = np.array([0.3, -1.0, 2.0, 0.5, 1.2])
    curved = curved_intervals([False] * 5)
    assert curved == [True] * 4
    for i in range(4):
        for u, at in ((0.0, i), (1.0, i + 1)):  # Rows of the identity at the sections
            w = weights([x**2 for x in h], curved, i, u)
            assert {j: c for j, c in w.items() if c != 0} == {at: 1.0}
        for u in (0.3, 0.8):
            assert sum(weights([x**2 for x in h], curved, i, u).values()) == pytest.approx(1)
    for i in range(3):  # C1: the same slope by the knots on both sides of a section
        assert value(h, curved, q, i, 1.0, True) / h[i] == pytest.approx(
            value(h, curved, q, i + 1, 0.0, True) / h[i + 1]
        )
    x = np.arange(5.0)
    parabola = 3 - x + 0.7 * x**2
    for i in range(4):
        for u in (0.3, 0.8):
            assert value([1.0] * 4, curved, parabola, i, u) == pytest.approx(
                3 - (i + u) + 0.7 * (i + u) ** 2
            )

    # A crease at section 1: intervals 0 and 1 are straight, and interval 2 starts in the direction of interval 1
    points = np.array([[0, 0], [1, 0.2], [2, 0.6], [2.5, 1.5], [2.6, 2.5]])
    curved = curved_intervals([False, True, False, False, False])
    assert curved == [False, False, True, True]
    assert value(h, curved, points, 0, 0.5) == pytest.approx(points[:2].mean(axis=0))
    start, straight = value(h, curved, points, 2, 0.0, True), points[2] - points[1]
    assert start[0] * straight[1] - start[1] * straight[0] == pytest.approx(0, abs=1e-12)
    assert np.dot(start, straight) > 0
    assert value(h, curved, points, 2, 1.0, True) / h[2] == pytest.approx(
        value(h, curved, points, 3, 0.0, True) / h[3]
    )

    # Next to an interval without length, the slope of the interval itself: a step ends the curve, with no special case
    curved = curved_intervals([False] * 5)
    stepped = [1.0, 0.0, 2.0, 1.5]
    assert value(stepped, curved, q, 2, 0.0, True) == pytest.approx(q[3] - q[2])
    assert value(stepped, curved, q, 0, 1.0, True) == pytest.approx(q[1] - q[0])
    assert value(stepped, curved, q, 1, 0.5) == pytest.approx((q[1] + q[2]) / 2)

    # Any spacing, also a step of 1e-9 or nothing between two sections of different values
    rng = np.random.default_rng(0)
    u = np.linspace(0, 1, 101)
    for trial in range(300):
        h = list(10.0 ** rng.uniform(-9, 1, 5))
        h[rng.integers(5)] = 0.0 if trial % 3 == 0 else h[0]
        q = rng.normal(size=6)
        creases = list(rng.random(6) < 0.2)
        curved = curved_intervals(creases)
        for i in range(5):
            w = weights([x**2 for x in h], curved, i, u)
            line = (1 - u) * q[i] + u * q[i + 1]
            around = q[max(i - 1, 0) : i + 3]
            assert np.all(np.isfinite(blend(w, q)))
            assert np.max(np.abs(blend(w, q) - line)) <= (3 + 2**0.5) / 8 * np.ptp(
                around
            ) + 1e-12


def elliptic_wing(loft: Literal["straight", "smooth"], n: int = 5) -> Wing:
    y = np.linspace(0, 4, n)
    return Wing(
        symmetric=True,
        loft=loft,
        xsecs=[
            WingXSec(xyz_le=[0.1 * yi, yi, 0], chord=c, airfoil=Airfoil("naca2412"))
            for yi, c in zip(y, np.sqrt(1 - (y / 4.2) ** 2))
        ],
    )


def test_smooth_loft_of_an_elliptic_wing():
    """
    Through 5 sections of an elliptic wing, the smooth loft curves also in its inboard interval (the root of a
    symmetric wing is an end of the curve), has the area of the curve, and the analyses see its straight pieces.
    """
    from scipy.integrate import quad

    smooth, straight = elliptic_wing("smooth"), elliptic_wing("straight")
    exact = 2 * quad(lambda y: (1 - (y / 4.2) ** 2) ** 0.5, 0, 4)[0]
    errors = [float(wing.area()) - exact for wing in (smooth, straight)]
    assert abs(errors[0]) < abs(errors[1]) / 4
    pieces = smooth.subdivide_sections(4)
    assert pieces.loft == "straight" and len(pieces.xsecs) == 17
    assert [x.chord for x in pieces.xsecs[::4]] == pytest.approx(
        [x.chord for x in smooth.xsecs], abs=1e-15
    )
    middle = (smooth.xsecs[0].chord + smooth.xsecs[1].chord) / 2
    assert pieces.xsecs[2].chord - middle > 1e-3  # Curves inboard, too
    # The pieces converge on the curve, whose span and area the smooth wing has
    errors = [
        abs(float(smooth.subdivide_sections(k).area() - smooth.area()))
        for k in (4, 8, 16)
    ]
    assert errors[0] / errors[1] == pytest.approx(4, rel=0.1)
    assert errors[1] / errors[2] == pytest.approx(4, rel=0.1)
    fine = smooth.subdivide_sections(64)
    for method in ("volume", "mean_aerodynamic_chord", "aerodynamic_center"):
        assert getattr(fine, method)() == pytest.approx(
            getattr(smooth, method)(), rel=1e-5
        ), method

    # An airplane's analyses see the pieces; its wing has the measures of the curve
    airplane = asb.Airplane(wings=[smooth], s_ref=6, c_ref=1, b_ref=8)
    (placed,) = airplane.wings
    assert len(placed.xsecs) == 17 and placed.symmetric
    assert placed.area() == smooth.area()
    assert placed.area(per_section=True) == pytest.approx(pieces.area(per_section=True))
    assert placed.signed_distance([0.3, 1, 0]) == smooth.signed_distance([0.3, 1, 0])  # Of the curve
    # A resolution of an analysis counts per section of the curve, but at least its 4 pieces
    assert len(placed.subdivide_sections(8).xsecs) == 33
    assert len(placed.subdivide_sections(2).xsecs) == 17
    assert [x.chord for x in placed.subdivide_sections(8).xsecs] == pytest.approx(
        [x.chord for x in smooth.subdivide_sections(8).xsecs], abs=1e-14
    )
    aero = asb.VortexLatticeMethod(
        airplane, asb.OperatingPoint(velocity=10, alpha_deg=4), spanwise_resolution=1
    ).run()
    assert aero["CL"] == pytest.approx(
        asb.VortexLatticeMethod(
            asb.Airplane(wings=[pieces], s_ref=6, c_ref=1, b_ref=8),
            asb.OperatingPoint(velocity=10, alpha_deg=4),
            spanwise_resolution=1,
        ).run()["CL"],
        rel=1e-12,
    )


def test_smooth_loft_of_a_step_in_chord(jax_with_double_precision):
    """
    A chord step: two sections close together, or at the same place. The curve stays within the chords nearby, as
    the weights are bounded for any spacing, and at the same place, each side ends there in its own direction: the
    same in NumPy, `jax.jit()` and `Opti`, where that place is not known in advance.
    """
    jax = jax_with_double_precision

    def wing(gap, span=2.0):
        return Wing(
            symmetric=True,
            loft="smooth",
            xsecs=[
                WingXSec(xyz_le=np.array([0, y, 0]) * span / 2, chord=c, airfoil=Airfoil("naca0012"))
                for y, c in ((0, 1.0), (1, 1.0), (1 + gap, 0.6), (2, 0.5))
            ],
        )

    for gap in (0.0, 1e-3, 1e-1):
        chords = [x.chord for x in wing(gap).subdivide_sections(8).xsecs]
        assert 0.5 - 1e-12 < min(chords) and max(chords) < 1.02, gap
    area = wing(0.0).area()
    assert area == pytest.approx(3.1, rel=1e-12)  # Both sides take their own straight direction
    assert jax.jit(lambda span: wing(0.0, span).area())(2.0) == pytest.approx(area, rel=1e-12)
    opti = asb.Opti()
    span = opti.variable(init_guess=2.0)
    opti.subject_to(span == 2.0)
    assert opti.solve(verbose=False)(wing(0.0, span).area()) == pytest.approx(area, rel=1e-12)


def test_a_straight_loft_and_creases_are_ruled():
    """A straight loft is placed as given; a smooth one whose sections are all creases has the ruled pieces."""
    straight = elliptic_wing("straight")
    (placed,) = asb.Airplane(wings=[straight]).wings
    assert len(placed.xsecs) == 5 and placed._curve is None
    creased = elliptic_wing("smooth")
    for xsec in creased.xsecs:
        xsec.crease = True
    for a, b in zip(
        creased.subdivide_sections(4).xsecs, straight.subdivide_sections(4).xsecs
    ):
        assert (a.chord, a.twist_deg) == (b.chord, b.twist_deg)
        assert np.all(a.xyz_le == b.xyz_le)
    assert creased.area() == straight.area()
    with pytest.raises(ValueError, match="loft"):
        Wing(loft="spline")  # ty: ignore[invalid-argument-type]


def test_smooth_loft_of_a_blended_winglet():
    """
    A 4 m panel, a blend of 0.6 m radius and a 0.8 m winglet, as 5 sections: with creases at the root and the tip,
    the panel and the winglet stay straight, and the leading edge is within 1.2 mm of the true shape (not 19 mm).
    """
    R, Y0, H = 0.6, 4.0, 0.8
    angles = np.array([0, np.pi / 4, np.pi / 2])
    yz = [(0, 0)] + [(Y0 + R * np.sin(a), R - R * np.cos(a)) for a in angles]
    yz += [(Y0 + R, R + H)]

    def off_true_shape(wing):
        y, z = np.array([x.xyz_le[1:] for x in wing.subdivide_sections(32).xsecs]).T
        return np.max(
            np.where(
                y <= Y0,
                np.abs(z),
                np.where(
                    z <= R, np.abs(np.hypot(y - Y0, z - R) - R), np.abs(y - Y0 - R)
                ),
            )
        )

    def winglet(creases):
        return Wing(
            symmetric=True,
            loft="smooth",
            xsecs=[
                WingXSec(
                    xyz_le=[0, y, z],
                    chord=0.6,
                    airfoil=Airfoil("naca0012"),
                    crease=i in creases,
                )
                for i, (y, z) in enumerate(yz)
            ],
        )

    creased = winglet((0, 4))
    assert off_true_shape(creased) < 1.2e-3
    assert off_true_shape(winglet(())) > 0.015
    pieces = creased.subdivide_sections(4).xsecs
    assert all(x.xyz_le[2] == 0 for x in pieces[:5])  # The panel is straight
    assert all(x.xyz_le[1] == Y0 + R for x in pieces[-5:])  # And the winglet


def _curve_of(part):
    """The `_signed_distance._Curve` of a smooth part, as `signed_distance()` has it."""
    import numpy as onp

    import aerosandbox.geometry._signed_distance as sd

    kept = {}
    original = sd.signed_distance_to_loft

    def capture(points, loft, split_ends=False):
        kept["curve"] = loft.curve
        return original(points, loft, split_ends)

    setattr(sd, "signed_distance_to_loft", capture)
    try:
        part.signed_distance(onp.zeros((1, 3)))
    finally:
        setattr(sd, "signed_distance_to_loft", original)
    return kept["curve"]


def _curved_cross_sections(part, n: int, outline):
    """
    The cross-sections of a smooth part's curved surface at n even steps of each section, as `signed_distance()`
    defines them (`_signed_distance._curve_frames()`), (point, cross-section, xyz); `outline(share, slots, i)` gives
    the points (point, 2) of section i's cross-sections for their shares (or None, where they have one curve), of the
    shapes of these rows (`_Curve.shape_slots`: of a wing, the cross-sections' airfoils, then `_Curve.tangent_charts`).
    """
    import numpy as onp

    import aerosandbox.geometry._signed_distance as sd

    curve, rows = _curve_of(part), []
    for i in range(len(curve.curved)):
        t = onp.linspace(0, 1, n + 1)[: n + (i == len(curve.curved) - 1)]
        coefficients = onp.broadcast_to(curve.coefficients[i], t.shape + curve.coefficients[i].shape)
        values = [onp.broadcast_to(curve.values[j], t.shape + curve.values[j].shape) for j in curve.slots[i]]
        origin, u, v, share = sd._curve_frames(curve, coefficients, values, t)
        ab = outline(share, curve.shape_slots[i], i)  # (point, 2), or (t, point, 2)
        rows.append(origin[0][:, None] + ab[..., :1] * u[0][:, None] + ab[..., 1:] * v[0][:, None])
    return onp.concatenate(rows).transpose(1, 0, 2)


@pytest.mark.parametrize("kulfan", [False, True])
def test_smooth_wing_of_a_steady_taper_is_steady(kulfan):
    """
    Airfoils that thin steadily along a smooth wing (18, 15, 12 and 9%, evenly spaced) give a steady surface: the
    thickness at each x/c runs linearly along the span (the smooth step of before, flat at each cross-section, made a
    staircase of 3e-3 of the chord). And a cross-section inserted into a straight part (a straight wing's own, at its
    middle) changes nothing: the smooth wing through it has the straight wing's volume.
    """
    import numpy as onp

    def airfoil(name):
        return asb.KulfanAirfoil(name) if kulfan else Airfoil(name)

    wing = Wing(loft="smooth", xsecs=[WingXSec([0, y, 0], 1.0, airfoil=airfoil(f"naca00{t}"))
                                      for y, t in zip(range(4), (18, 15, 12, "09"))])  # fmt: skip
    thickness = []
    for y in onp.linspace(0, 1, 31):
        points = onp.asarray(wing.section_at(y)[0].coordinates)
        near = onp.abs(points[:, 0] - 0.3) < 0.02
        thickness.append(onp.ptp(points[near, 1]))
    assert onp.max(onp.abs(onp.diff(thickness, 2))) < 1e-12
    assert thickness[0] - thickness[-1] > 0.05

    a, b = WingXSec([0, 0, 0], 1.0, airfoil=airfoil("naca2412")), WingXSec([0.3, 2, 0.2], 0.5, airfoil=airfoil("naca0008"))
    straight = Wing(xsecs=[a, b])
    smooth = Wing(loft="smooth", xsecs=[a, straight.subdivide_sections(2).xsecs[1], b])
    assert smooth.volume() == pytest.approx(straight.volume(), rel=1e-12)


@pytest.mark.parametrize("mix", ["coordinates", "kulfan and coordinates", "drawn flap", "one airfoil"])
def test_pieces_approach_the_smooth_wing(mix):
    """
    The pieces of `subdivide_sections()` approach the smooth wing, also at a root on the plane of symmetry with
    dihedral, whose cut fades along the first piece of the curve: their cross-sections there move by as much of it.
    (They ended 1.2e-3 of the volume off, however many pieces, where the airfoils differ.)
    """
    import numpy as onp

    first, second = {
        "coordinates": (Airfoil("naca0012"), Airfoil("naca4412")),
        "kulfan and coordinates": (asb.KulfanAirfoil("mh60"), Airfoil("naca4412")),
        "drawn flap": (Airfoil("e423").add_control_surface(deflection_deg=-26, hinge_point_x=0.7), Airfoil("naca0012")),
        "one airfoil": (Airfoil("naca2412"),) * 2,
    }[mix]
    xsecs = [WingXSec([0, 0, 0], 0.71, twist_deg=3.7, airfoil=first), WingXSec([0.14, 0.57, 0.11], 0.57, twist_deg=2.5, airfoil=second),
             WingXSec([0.16, 1.03, 0.21], 0.65, twist_deg=4.9, airfoil=second)]  # fmt: skip
    for wing in (Wing(symmetric=True, loft="smooth", xsecs=xsecs), Wing(symmetric=True, loft="smooth", xsecs=xsecs[::-1])):
        volume = wing.volume()
        errors = [abs(wing.subdivide_sections(n).volume() / volume - 1) for n in (8, 16)]
        assert errors[1] < 0.3 * errors[0]  # As 1 / n^2
        assert errors[1] < 3e-4

    ### A straight wing with kinks of 20 degrees at its root and between: its pieces' skin lies in the planes that cut the
    ### whole's there, between the ends' planes (which bisect the kinks), so that they are its surface, to rounding for
    ### one airfoil. Between two, the whole's cut lies in no plane: 1.5e-4 to 7e-4 of the volume (it was 1.8e-3 to 7e-3).
    kinked = [WingXSec([0, 0, 0], 0.71, twist_deg=3.7, airfoil=first), WingXSec([0.1, 0.5, 0.09], 0.6, twist_deg=1, airfoil=second),
              WingXSec([0.2, 0.9, 0.32], 0.5, twist_deg=-2, airfoil=first)]  # fmt: skip
    rounding = mix == "one airfoil"
    points = onp.random.default_rng(0).uniform([-0.1, -0.95, -0.1], [0.8, 0.95, 0.4], (40, 3))
    for wing in (Wing(symmetric=True, xsecs=kinked), Wing(xsecs=kinked[::-1])):
        volume, center, distances = wing.volume(), wing.mass_properties(density=1).xyz_cg, wing.signed_distance(points)
        for n in (2, 8):
            pieces = wing.subdivide_sections(n)
            assert pieces.volume() == pytest.approx(volume, rel=1e-13 if rounding else 1e-3)
            assert pieces.mass_properties(density=1).xyz_cg == pytest.approx(center, abs=1e-13 if rounding else 4e-4)
        assert pieces.signed_distance(points) == pytest.approx(distances, abs=1e-13 if rounding else 1.2e-3)
        ### Each piece carries its plane: cut again, or made anew of the same cross-sections, it is the same surface; an
        ### edit of a piece (or one left out) moves it, as a new wing of the edited cross-sections
        again = wing.subdivide_sections(2).subdivide_sections(4)
        assert again.volume() == pytest.approx(volume, rel=1e-13 if rounding else 1e-3)
        assert Wing(symmetric=wing.symmetric, xsecs=pieces.xsecs).volume() == pytest.approx(pieces.volume(), rel=1e-13)
        edited = pieces.copy()
        edited.xsecs[3].chord *= 1.2
        del edited.xsecs[5]
        assert edited.volume() > pieces.volume() * 1.01
        fresh = Wing(symmetric=wing.symmetric, xsecs=[x.copy() for x in edited.xsecs])
        assert edited.volume() == pytest.approx(fresh.volume(), rel=1e-13)


def test_pieces_that_miss_the_whole_warn():
    """
    Beside a kink of 45 degrees (the root of a symmetric wing on the plane of symmetry) between two different airfoils,
    the whole's cross-sections lie in no plane, and its pieces' (in planes) miss it by more than 1e-3 of the volume:
    `subdivide_sections()` says so, with the cures. (Without a word, those pieces were 4.5% off on a winglet.)
    """
    xsecs = [WingXSec([0, 0, 0], 1.0, airfoil=Airfoil("e423")), WingXSec([0.1, 0.5, 0.5], 0.6, airfoil=Airfoil("naca0012"))]
    wing = Wing(name="w", symmetric=True, xsecs=xsecs)
    with pytest.warns(UserWarning, match=r"pieces of section 0 of the wing 'w' .* off.* use the wing itself"):
        pieces = wing.subdivide_sections(8)
    assert abs(pieces.volume() / wing.volume() - 1) > 1e-3
    with warnings.catch_warnings(action="error"):  # Of one airfoil, they are the whole
        Wing(symmetric=True, xsecs=[WingXSec(x.xyz_le, x.chord, airfoil=Airfoil("e423")) for x in xsecs]).subdivide_sections(8)


def test_smooth_wing_never_leaves_its_airfoils():
    """
    Between two cross-sections of a smooth wing (of one chord, unevenly spaced), the camber and the thickness at each
    x/c of the two airfoils' points stay between those of the two airfoils, so the sides never cross (with the curve's
    own 4 weights, some negative, the trailing edge's corners crossed between sd7037 and e423). A smooth wing of Kulfan
    airfoils has Kulfan airfoils between them, whose parameters stay between the two airfoils' (their thickness can dip
    below both where they differ much: Peter, 2027-01-02), and whose charts are their formulas.
    """
    import numpy as onp

    from aerosandbox.geometry._chart import _KulfanChart, chart_of, union_knots

    def camber_and_thickness(chart, angles):
        upper, lower = (chart.evaluate(side, angles)[1] for side in (0, 1))
        return (upper + lower) / 2, upper - lower

    names = ("sd7037", "e423", "naca0012", "naca4415")
    for airfoils in ([Airfoil(n) for n in names], [asb.KulfanAirfoil(n) for n in names]):
        wing = Wing(loft="smooth", xsecs=[WingXSec([0.1 * y, y, 0.02 * y], 0.5, airfoil=a)
                                          for y, a in zip((0, 0.4, 1.5, 1.8), airfoils)])  # fmt: skip
        charts = [chart_of(a) for a in airfoils]
        pieces = wing.subdivide_sections(8).xsecs
        for k, xsec in enumerate(pieces[:-1]):
            i = k // 8
            if isinstance(xsec.airfoil, asb.KulfanAirfoil):
                assert type(chart_of(xsec.airfoil)) is _KulfanChart
                parameters = [lambda f: (f.upper_weights + f.lower_weights) / 2, lambda f: (f.upper_weights - f.lower_weights) / 2,
                              lambda f: f.TE_thickness, lambda f: f.leading_edge_weight]  # Camber and thickness weights
                for get in parameters:
                    a, b = (get(airfoils[j]) for j in (i, i + 1))
                    own = get(xsec.airfoil)
                    assert onp.all(own >= onp.minimum(a, b) - 1e-15) and onp.all(own <= onp.maximum(a, b) + 1e-15)
                continue
            own_charts = charts[i : i + 2]  # At the points of the two airfoils (between, the tangents' curves)
            angles = onp.union1d(union_knots(own_charts, 0), union_knots(own_charts, 1))
            ends = [camber_and_thickness(charts[j], angles) for j in (i, i + 1)]
            for own, a, b in zip(camber_and_thickness(chart_of(xsec.airfoil), angles), *ends):
                assert onp.all(own >= onp.minimum(a, b) - 1e-12) and onp.all(own <= onp.maximum(a, b) + 1e-12)


def test_smooth_wing_is_C1_in_its_airfoils():
    """
    Where a smooth wing's airfoils stop changing one way (here, the trailing edge's thickness of the middle one passes
    that of the first), its tangent there goes through zero: the volume's derivative is continuous, and PyTorch's
    matches differences on both sides and there. Where all are equal, PyTorch gives each partial derivative.
    """
    torch = pytest.importorskip("torch")
    import numpy as onp

    def volume(p):
        airfoils = [asb.KulfanAirfoil("naca0012") for _ in range(3)]
        for af, thickness in zip(airfoils, (0.002, p, 0.006)):
            af.TE_thickness = thickness
        wing = Wing(loft="smooth", xsecs=[WingXSec(np.stack([0.0 * p, 1.0 * k + 0 * p, 0.0 * p]), 1.0, airfoil=af)
                                          for k, af in enumerate(airfoils)])  # fmt: skip
        return wing.volume()

    slopes = []
    for p0 in (0.002 - 1e-4, 0.002, 0.002 + 1e-4):
        p = torch.tensor(p0, dtype=torch.float64, requires_grad=True)
        (slope,) = torch.autograd.grad(torch.as_tensor(volume(np.adopt(p))), p)
        h = 1e-7
        assert slope.item() == pytest.approx((volume(p0 + h) - volume(p0 - h)) / (2 * h), rel=1e-6)
        slopes.append(slope.item())
    assert abs(slopes[2] - slopes[0]) < 0.01 * abs(slopes[1])
    assert abs(slopes[1] - (slopes[0] + slopes[2]) / 2) < 1e-3 * abs(slopes[1])
    ### Where all are equal (airfoils and chords), both slopes are zero and the tangent is not differentiable, but each
    ### partial derivative is there, finite: by the trailing edge's thickness of the middle one, and by each chord
    def volume_of(thickness, chord):
        airfoils = [asb.KulfanAirfoil("naca0012") for _ in range(3)]
        for af, t in zip(airfoils, (0.002, thickness, 0.002)):
            af.TE_thickness = t
        wing = Wing(loft="smooth", xsecs=[WingXSec(np.stack([0.0 * chord, 1.0 * k + 0 * chord, 0.0 * chord]), c, airfoil=af)
                                          for k, (af, c) in enumerate(zip(airfoils, (1.0, chord, 1.0)))])  # fmt: skip
        return wing.volume()

    t, c = (torch.tensor(1.0 * v, dtype=torch.float64, requires_grad=True) for v in (0.002, 1.0))
    gradient = torch.autograd.grad(torch.as_tensor(volume_of(np.adopt(t), np.adopt(c))), (t, c))
    h = 1e-7
    differences = [(volume_of(0.002 + h, 1.0) - volume_of(0.002 - h, 1.0)) / (2 * h),
                   (volume_of(0.002, 1.0 + h) - volume_of(0.002, 1.0 - h)) / (2 * h)]
    assert [g.item() for g in gradient] == pytest.approx(differences, rel=1e-6)


def test_volume_and_mass_of_smooth_lofts_are_those_of_the_curved_surface():
    """
    A smooth winglet's `volume()` is `mass_properties(density=1).mass`, and both are the volume of its curved surface,
    as `signed_distance()` defines it (an independent integral: its cross-sections at 64 and 128 steps of each section,
    as polygons of 1001 and 2001 points of the airfoils' curves per side, joined by straight pieces, extrapolated), also with blended airfoils and with the root cut of a symmetric wing;
    so are the center of gravity and the inertia. (Before, 7e-4 more and 6e-4 less.)
    """
    import numpy as onp

    from aerosandbox.geometry._chart import spaced
    from aerosandbox.geometry.wing import _faceted_volumes
    from aerosandbox.weights.mass_properties_of_shapes import _mass_properties_of_loft

    a, b = asb.KulfanAirfoil("naca2412"), asb.KulfanAirfoil("naca0008")
    places = [([0, 0, 0], 1, 4), ([0.2, 1, 0.3], 0.7, 0), ([0.4, 2, 0.9], 0.4, -3), ([0.5, 2.3, 1.6], 0.2, -3)]
    names = ["Ixx", "Iyy", "Izz", "Ixy", "Iyz", "Ixz"]
    for symmetric, airfoils in ((False, [a, a, b, b]), (True, [a] * 4), (True, [a, b, a, b])):
        wing = Wing(
            symmetric=symmetric,
            loft="smooth",
            xsecs=[WingXSec(xyz_le=p, chord=c, twist_deg=t, airfoil=f) for (p, c, t), f in zip(places, airfoils)],
        )
        def outline(share, slots, i):
            if share is None:
                return coordinates[i]
            return sum(f[0][:, None, None] * coordinates[j] for f, j in zip(share, slots))

        mass = wing.mass_properties(density=1)
        assert wing.volume() == pytest.approx(mass.mass, rel=1e-14)
        found = []
        for n in (64, 128):
            charts = wing._charts() + _curve_of(wing).tangent_charts  # Of the airfoils, then of their tangents
            coordinates = [onp.asarray(c) for c in spaced(charts, 1 + 1000 * n // 64)]
            points = _curved_cross_sections(wing, n, outline)
            props = _mass_properties_of_loft(list(points.transpose(1, 0, 2)), list(points[0]), 1.0, 0, 0, "")
            assert props.mass == pytest.approx(onp.sum(_faceted_volumes(points)), rel=1e-12)
            if symmetric:
                mirrored = props.copy()
                mirrored.y_cg, mirrored.Ixy, mirrored.Iyz = -mirrored.y_cg, -mirrored.Ixy, -mirrored.Iyz
                props = props + mirrored
            found.append(onp.array([getattr(props, k) for k in ["mass", "x_cg", "z_cg"] + names]))
        exact = (4 * found[1] - found[0]) / 3
        assert wing.volume() == pytest.approx(exact[0], rel=1e-10)
        assert [mass.x_cg, mass.z_cg] == pytest.approx(exact[1:3], rel=1e-9)
        assert [getattr(mass, k) for k in names] == pytest.approx(exact[3:], abs=1e-9 * onp.max(exact[3:]))
        assert abs(wing.subdivide_sections(4).volume() / wing.volume() - 1) > 1e-4  # Not that of the pieces


@pytest.mark.parametrize("library", ["torch", "jax", "opti"])
def test_derivatives_of_smooth_lofts(library, request):
    """Measures of the curve and points of its pieces, by sizes and places, against central differences."""
    af = Airfoil("naca2412")

    def measures(p):
        c, y, w = p[0], p[1], p[2]
        wing = Wing(
            symmetric=True,
            loft="smooth",
            xsecs=[
                WingXSec(
                    xyz_le=np.stack([0.1 * k * y, k * y, 0.05 * k * k * y]),
                    chord=c * (1 - 0.2 * k),
                    twist_deg=-k,
                    airfoil=af,
                )
                for k in range(4)
            ],
        )
        fuselage = asb.Fuselage(
            loft="smooth",
            xsecs=[
                asb.FuselageXSec(xyz_c=[x, 0, 0], radius=w * (0.2 + 0.1 * x - 0.03 * x**2))
                for x in (0.0, 0.5, 1.5, 3.0, 3.5)
            ],
        )
        airplane = asb.Airplane(wings=[wing], fuselages=[fuselage])
        (placed,) = airplane.wings
        return [
            wing.area(),
            wing.volume(),
            wing.mean_aerodynamic_chord(),
            placed.xsecs[5].chord,
            placed.xsecs[6].xyz_le[2],
            fuselage.volume(),
            fuselage.area_wetted(),
            airplane.fuselages[0].xsecs[5].width,
        ]

    p0 = np.array([1.0, 1.5, 0.8])
    eps = 1e-6
    differences = np.stack(
        [
            (
                np.array([float(v) for v in measures(p0 + eps * e)])
                - np.array([float(v) for v in measures(p0 - eps * e)])
            )
            / (2 * eps)
            for e in np.eye(3)
        ],
        axis=1,
    )
    if library == "torch":
        torch = pytest.importorskip("torch")
        p = torch.tensor(p0, requires_grad=True)
        jacobian = np.stack(
            [torch.autograd.grad(v, p, retain_graph=True)[0].numpy() for v in measures(p)]
        )
    elif library == "jax":
        jax = request.getfixturevalue("jax_with_double_precision")
        jacobian = np.array(
            jax.jacfwd(lambda p: jax.numpy.stack(measures(p)))(jax.numpy.array(p0))
        )
    else:
        opti = asb.Opti()
        p = opti.variable(init_guess=p0)
        slopes = [np.gradient_of(lambda p, k=k: measures(p)[k], p) for k in range(8)]
        opti.subject_to(p == p0)
        sol = opti.solve(verbose=False)
        jacobian = np.stack([np.asarray(sol(s)) for s in slopes])
    assert jacobian == pytest.approx(differences, abs=1e-7)


def test_smooth_wings_in_frames_and_many_airplanes():
    """A smooth wing on a turned frame is the turned curve; `torch.vmap()` places a batch of them."""
    torch = pytest.importorskip("torch")
    wing = elliptic_wing("smooth")
    pieces = np.array([x.xyz_le for x in wing.subdivide_sections(4).xsecs])

    def tips(angle):
        moved = elliptic_wing("smooth")
        moved.frame = asb.Frame(xyz=[1.0, 0.0, 0.5], axis="x", angle_deg=angle)
        (placed,) = asb.Airplane(parts=[moved]).wings
        return np.stack([x.xyz_le for x in placed.xsecs])

    for angle in (0.0, 20.0):
        c, s = np.cosd(angle), np.sind(angle)
        turned = pieces @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) + [1, 0, 0.5]
        assert tips(angle) == pytest.approx(turned, abs=1e-12)
    angles = torch.tensor([0.0, 20.0], dtype=torch.float64)
    batch = torch.vmap(tips)(angles).numpy()
    assert batch[1] == pytest.approx(tips(20.0), abs=1e-12)


def _five_wings() -> dict:
    """Wings of different airfoils: with a flap, with blunt and sharp trailing edges, given from the tip, and smooth."""
    sd, e423, n12 = Airfoil("sd7037"), Airfoil("e423"), Airfoil("naca0012")
    flap = n12.add_control_surface(deflection_deg=15, hinge_point_x=0.7)

    def wing(airfoils, loft="straight", **kwargs):
        places = [([0, 0, 0], 1.0, 2), ([0.1, 1, 0.05], 0.8, 0), ([0.25, 1.8, 0.2], 0.5, -3), ([0.4, 2.3, 0.5], 0.3, -4)]
        return Wing(loft=loft, xsecs=[WingXSec(xyz_le=p, chord=c, twist_deg=t, airfoil=a)
                                      for (p, c, t), a in zip(places, airfoils)], **kwargs)

    tip_first = wing([sd, e423, n12], symmetric=True)
    tip_first.xsecs = tip_first.xsecs[::-1]
    return {
        "different airfoils": wing([sd, e423, n12, sd]),
        "a flap": wing([n12, flap, flap]),
        "blunt and sharp edges": wing([sd.set_TE_thickness(0.02), e423, n12.set_TE_thickness(0.01)]),
        "tip first": tip_first,
        "smooth": wing([sd, e423, n12, sd], loft="smooth"),
    }


@pytest.mark.parametrize("name", list(_five_wings()))
def test_one_surface_for_all_questions(name):
    """
    The one surface between two airfoils, at the same x/c of each (`aerosandbox.geometry._chart`): `volume()` and the
    mass are its volume; the meshes of `mesh_body()` (of the pieces of a smooth loft) and `closed_surface()` converge to
    it, extrapolated from two resolutions; `signed_distance()` is zero at its points, those of `section_at()`.
    """
    import numpy as onp
    from scipy.spatial.transform import Rotation

    wing = _five_wings()[name]
    volume = wing.volume()
    assert wing.mass_properties(density=1).mass == pytest.approx(volume, rel=1e-13)

    def mesh_volume(points, faces):  # Of its bilinear quadrilaterals: the mean of both ways to cut them in two
        p, f = onp.asarray(points, dtype=float), onp.asarray(faces)
        cuts = [onp.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]), onp.concatenate([f[:, [0, 1, 3]], f[:, [1, 2, 3]]])]
        return onp.mean([onp.sum(onp.einsum("ij,ij->i", p[c[:, 0]], onp.cross(p[c[:, 1]], p[c[:, 2]]))) / 6 for c in cuts])

    smooth = wing.loft == "smooth"
    meshes = [  # Each at twice the resolution: the error falls by 4
        mesh_volume(*(wing.subdivide_sections(8 * k) if smooth else wing).mesh_body(chordwise_resolution=100 * k))
        for k in (1, 2)
    ]
    # (A smooth loft's pieces end in the planes of their end segments, not of the curve's tangent there: 3e-4 / K here)
    assert (4 * meshes[1] - meshes[0]) / 3 == pytest.approx(volume, rel=3e-5 if smooth else 1e-5)  # (Corners: slower)
    if importlib.util.find_spec("manifold3d") is not None:  # (Not in a basic installation)
        surfaces = [
            asb.Airplane(wings=[wing.subdivide_sections(8 * k) if smooth else wing]).closed_surface(triangles=t).volume()
            for k, t in ((1, 20_000), (2, 80_000))
        ]
        assert (4 * surfaces[1] - surfaces[0]) / 3 == pytest.approx(volume, rel=5e-5)
    for fraction in (0.0, 0.3, 0.75):
        polygon, frame = wing.section_at(fraction)
        turn = onp.eye(3) if frame.angle_deg == 0 else Rotation.from_rotvec(
            onp.radians(frame.angle_deg) * onp.asarray(frame.axis)
        ).as_matrix()
        uv = onp.asarray(polygon.coordinates)
        points = onp.asarray(frame.xyz) + uv[:, :1] * turn[:, 0] + uv[:, 1:] * turn[:, 2]
        assert onp.max(onp.abs(wing.signed_distance(points))) < 1e-12


def test_one_surface_splits_and_fits():
    """
    Between two airfoils at the same x/c, the section of a straight wing of one chord and no twist at the fraction s of
    its span has the area (1 - s)^2 A_aa + 2 s (1 - s) A_ab + s^2 A_bb, with A_ab the integral of (x_a dz_b + x_b dz_a) / 2
    along the curves: so its volume is their mean, splitting it changes nothing to rounding, and fitting its airfoils
    as Kulfan airfoils changes its volume by what the fits change of these three areas alone. (Before, splitting moved
    the surface by up to 1.4e-5 of the chord, and fitting changed the volume by up to 0.34%.)
    """
    import numpy as onp

    from aerosandbox.geometry import _chart

    def areas(airfoils):  # A_aa, A_ab, A_bb
        (a, b), w = _chart.samples([_chart.chart_of(f) for f in airfoils])
        return [onp.sum(w * a[0] * a[3]), onp.sum(w * (a[0] * b[3] + b[0] * a[3])) / 2, onp.sum(w * b[0] * b[3])]

    for pair in (("sd7037", "e423"), ("naca2412", "naca0024"), ("fx63137", "naca0009")):
        airfoils = [Airfoil(name) for name in pair]
        kulfans = [a.to_kulfan_airfoil() for a in airfoils]
        volumes = []
        for foils in (airfoils, kulfans):
            wing = Wing(xsecs=[WingXSec([0, y, 0], 0.5, airfoil=a) for y, a in zip((0, 2), foils)])
            assert wing.volume() == pytest.approx(2 * 0.5**2 * onp.mean(areas(foils)), rel=1e-13)
            assert wing.subdivide_sections(3).volume() == pytest.approx(wing.volume(), rel=1e-13)
            volumes.append(wing.volume())
        change = 2 * 0.5**2 * onp.mean(onp.subtract(areas(kulfans), areas(airfoils)))
        assert volumes[1] - volumes[0] == pytest.approx(change, abs=1e-15)


def test_volume_of_one_cross_section():
    """A wing of one cross-section has no volume, as in 4.6 (it gave None)."""
    wing = Wing(xsecs=[WingXSec([0, 0, 0], 1.0, airfoil=Airfoil("naca0012"))])
    assert wing.volume() == 0
    assert len(wing.volume(per_section=True)) == 0


def test_smooth_wing_of_unknown_coordinates_and_chords():
    """Its cross-sections would be fits as Kulfan airfoils, which need numbers: an error that names the wing and the
    cure (it was a `TypeError` of `np.argmax()`)."""
    import numpy as onp

    opti = asb.Opti()
    points = onp.asarray(Airfoil("naca2412").coordinates)
    airfoil = Airfoil("var", coordinates=np.stack([points[:, 0], opti.variable(init_guess=points[:, 1])], axis=1))
    xsecs = [WingXSec([0, 0, 0], 1.0, airfoil=airfoil), WingXSec([0, 1, 0.1], opti.variable(init_guess=0.8),
             airfoil=Airfoil("naca0012")), WingXSec([0, 2, 0.4], 0.6, airfoil=airfoil)]  # fmt: skip
    with pytest.raises(ValueError, match="The smooth wing 'w' joins the airfoil 'var'.*`KulfanAirfoil`"):
        Wing(name="w", symmetric=True, loft="smooth", xsecs=xsecs).subdivide_sections(4)
