import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision
import casadi as cas
import numpy as onp
import pytest
import re
import warnings
from typing import Any


def _control_surface_airplane(control_surfaces):
    """A simple symmetric rectangular wing, with the given control surfaces on its inboard xsec."""
    airfoil = asb.Airfoil("naca0008")
    return asb.Airplane(
        xyz_ref=[0.25, 0, 0],
        wings=[
            asb.Wing(
                name="Wing",
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, 0, 0],
                        chord=1,
                        airfoil=airfoil,
                        control_surfaces=control_surfaces,
                    ),
                    asb.WingXSec(
                        xyz_le=[0, 5, 0],
                        chord=1,
                        airfoil=airfoil,
                    ),
                ],
            )
        ],
    )


@pytest.mark.parametrize(
    "symmetric, section, key, avl_value",
    [
        (True, 0, "CL", 0.13848),  # Inboard flap
        (True, 0, "Cm", -0.16608),
        (False, 1, "Cl", -0.02679),  # Outboard aileron
    ],
)
def test_control_surface_matches_avl(symmetric, section, key, avl_value):
    """
    Compare with AVL 3.40 on a fine lattice (12 x 50 panels per side, CLAF = 1), for a tapered wing with
    30 degrees of sweep, and a hinge line that falls inside a panel.
    """
    xsecs = [
        asb.WingXSec(
            xyz_le=[y * onp.tan(onp.radians(30)) + (1 - chord) / 4, y, 0],
            chord=chord,
            airfoil=asb.Airfoil("naca0006"),
        )
        for y, chord in [(0, 1), (2, 0.75), (4, 0.5)]
    ]
    xsecs[section].control_surfaces = [
        asb.ControlSurface(symmetric=symmetric, hinge_point=0.72, deflection_deg=5)
    ]
    aero = asb.VortexLatticeMethod(
        airplane=asb.Airplane(
            xyz_ref=[0.25, 0, 0],
            wings=[asb.Wing(symmetric=True, xsecs=xsecs)],
            s_ref=6,
            c_ref=0.75,
            b_ref=8,
        ),
        op_point=asb.OperatingPoint(velocity=20, alpha_deg=0),
    ).run()
    assert aero[key] == pytest.approx(avl_value, rel=0.02)
    # Flaps do not roll the airplane, and ailerons do not lift it.
    for other in ("Cl", "Cn") if symmetric else ("CL", "Cm"):
        assert aero[other] == pytest.approx(0, abs=1e-9)


def test_rudder_with_any_symmetry():
    """A wing without a mirrored half has only one control surface, with the same sign at either setting."""

    airfoil = asb.Airfoil("naca0008")

    def get_side_force(**kwargs):
        rudder = asb.ControlSurface(deflection_deg=10, **kwargs)
        fin = asb.Wing(
            xsecs=[
                asb.WingXSec([0, 0, z], 1, airfoil=airfoil, control_surfaces=[rudder])
                for z in (0, 2)
            ]
        )
        op_point = asb.OperatingPoint(velocity=10)
        return asb.VortexLatticeMethod(asb.Airplane(wings=[fin]), op_point).run()["Y"]

    assert get_side_force(symmetric=True) < -10  # The trailing edge moves to the right
    assert get_side_force(symmetric=False) == pytest.approx(
        get_side_force(symmetric=True)
    )


def test_optimization_of_taper_and_angle_of_attack():
    """
    At a given span and area, a straight wing has the least induced drag with a taper ratio of about 0.4, almost as
    little as an elliptic one (J. D. Anderson, "Fundamentals of Aerodynamics", Section 5.3). With a vortex lattice, it
    is 0.45 on fine meshes. The lift-to-drag ratio is highest where the induced drag is that at zero lift.
    """
    span, area, CD0 = 8, 8, 0.01
    opti = asb.Opti()
    alpha = opti.variable(init_guess=0, lower=-30, upper=30)
    taper = opti.variable(init_guess=0.7, lower=0.01, upper=1)
    root_chord = 2 * area / span / (1 + taper)
    xsecs = [
        asb.WingXSec([-chord / 4, y, 0], chord, airfoil=asb.Airfoil("naca0012"))
        for y, chord in ((0, root_chord), (span / 2, taper * root_chord))
    ]
    aero = asb.VortexLatticeMethod(
        asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=xsecs)], s_ref=area),
        asb.OperatingPoint(velocity=10, alpha_deg=alpha),
        spanwise_resolution=6,
        chordwise_resolution=2,
        align_trailing_vortices_with_wind=True,
    ).run()
    LD = aero["CL"] / (aero["CD"] + CD0)
    opti.minimize(-LD)
    sol = opti.solve(verbose=False)

    # The optimum is flat: from a taper ratio of 0.2 to 1, the lift-to-drag ratio changes by only 1%.
    assert sol(taper) == pytest.approx(0.45, abs=0.1)
    assert sol(aero["CD"]) == pytest.approx(CD0, rel=0.01)
    assert sol(LD) == pytest.approx(
        0.5 * (np.pi * span**2 / area / CD0) ** 0.5, rel=0.015
    )


def test_control_surface_deflection_is_differentiable():
    """The deflection angle must be usable as an optimization variable (the analysis stays differentiable)."""
    opti = asb.Opti()
    deflection = opti.variable(init_guess=5.0)
    airfoil = asb.Airfoil("naca0008")
    airplane = asb.Airplane(
        xyz_ref=[0.25, 0, 0],
        wings=[
            asb.Wing(
                name="Wing",
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, 0, 0],
                        chord=1,
                        airfoil=airfoil,
                        control_surfaces=[
                            asb.ControlSurface(
                                name="flap", hinge_point=0.7, deflection_deg=deflection
                            )
                        ],
                    ),
                    asb.WingXSec(xyz_le=[0, 5, 0], chord=1, airfoil=airfoil),
                ],
            )
        ],
    )
    aero = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=asb.OperatingPoint(velocity=10, alpha_deg=0),
        spanwise_resolution=6,
        chordwise_resolution=8,
    ).run()
    opti.subject_to(aero["CL"] == 0.5)
    sol = opti.solve(verbose=False)
    assert np.isfinite(sol(deflection))
    assert sol(aero["CL"]) == pytest.approx(0.5, abs=1e-6)


def test_hinge_moves_without_a_kink():
    """
    A chordwise node of the lattice is on each hinge line, so the lift changes smoothly as the hinge moves: on either side
    of a node of the cosine spacing, its slope by the hinge's x/c was -0.48 and -0.71, where the panel that the hinge
    crossed was deflected in part. Its derivatives are exact in an optimization, in PyTorch and in JAX. A hinge on a node
    leaves the lattice as it is.
    """
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")

    def analyze(hinge):
        surface = asb.ControlSurface(hinge_point=hinge, deflection_deg=5)
        return asb.VortexLatticeMethod(
            _control_surface_airplane([surface] if hinge is not None else []),
            asb.OperatingPoint(velocity=10, alpha_deg=2),
            spanwise_resolution=2,
            chordwise_resolution=10,
        )

    def get_CL(hinge):
        return analyze(hinge).run()["CL"]

    node = float(np.cosspace(0, 1, 11)[7])
    step = 1e-6
    slopes = []
    for h0 in (node - 1e-3, node, node + 1e-3):
        expected = (get_CL(h0 + step) - get_CL(h0 - step)) / (2 * step)
        slopes.append(expected)
        opti = asb.Opti()
        h = opti.variable(init_guess=h0)
        assert opti.value(np.gradient_of(get_CL, h)) == pytest.approx(expected, rel=1e-5)
        h = torch.tensor(h0, dtype=torch.float64, requires_grad=True)
        (slope,) = torch.autograd.grad(get_CL(h), h)
        assert float(slope) == pytest.approx(expected, rel=1e-5)
        with jax_in_double_precision():
            slope = jax.jit(jax.grad(get_CL))(h0)
        assert float(slope) == pytest.approx(expected, rel=1e-5)
    assert slopes[0] == pytest.approx(slopes[2], rel=0.02)

    with_hinge, without = analyze(node), analyze(None)
    with_hinge.run()
    without.run()
    for name in ("collocation_points", "vortex_centers", "areas"):
        assert np.array_equal(getattr(with_hinge, name), getattr(without, name))


@pytest.mark.parametrize("airfoil", [asb.KulfanAirfoil("naca2412"), asb.Airfoil("naca2412")], ids=["kulfan", "coordinates"])
def test_derivative_by_the_hinge_is_finite(airfoil):
    """
    The camber of a `KulfanAirfoil` has an infinite slope at the leading edge, whose node does not move with the hinge: the
    derivative of Cm by the hinge's x/c was NaN, in PyTorch and in JAX, in both modes. It is the same in each library.
    """
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    from aerosandbox.numpy._dispatch import jacobian_of

    def get_Cm(hinge):
        xsecs = [
            asb.WingXSec(
                xyz_le=[0, 0, 0],
                chord=1,
                airfoil=airfoil,
                control_surfaces=[asb.ControlSurface(hinge_point=hinge, deflection_deg=5)],
            ),
            asb.WingXSec(xyz_le=[0, 5, 0], chord=0.5, airfoil=airfoil),
        ]
        return asb.VortexLatticeMethod(
            asb.Airplane(xyz_ref=[0.02, 0, 0], wings=[asb.Wing(symmetric=True, xsecs=xsecs)]),
            asb.OperatingPoint(velocity=20, alpha_deg=5),
            spanwise_resolution=1,
            chordwise_resolution=4,
        ).run()["Cm"]

    expected = float(jacobian_of(get_Cm, 0.75))
    assert np.isfinite(expected) and expected != 0
    opti = asb.Opti()
    h = opti.variable(init_guess=0.75)
    assert float(opti.value(np.gradient_of(get_Cm, h))) == pytest.approx(expected, rel=1e-9)
    h = torch.tensor(0.75, dtype=torch.float64, requires_grad=True)
    (slope,) = torch.autograd.grad(get_Cm(h), h)
    assert float(slope) == pytest.approx(expected, rel=1e-9)
    with jax_in_double_precision():
        slope = jax.jacfwd(get_Cm)(0.75)
    assert float(slope) == pytest.approx(expected, rel=1e-9)


def test_two_hinges_close_together():
    """
    Two flaps, whose hinges come closer: the panel between them shrinks, and the solid core of the bound vortex in
    front of it ends before the next one. Its radius came from the spacing as it was before the nodes moved, so the next
    bound vortex fell inside: CL fell and rose with the distance, and jumped by 4.6% from 0.025 to 0.02, where the second
    hinge has the same nearest node as the first and deflects part of a panel.
    """

    def get_CL(distance):
        flaps = [asb.ControlSurface(hinge_point=h, deflection_deg=5) for h in (0.7, 0.7 + distance)]
        return asb.VortexLatticeMethod(
            _control_surface_airplane(flaps),
            asb.OperatingPoint(velocity=10, alpha_deg=2),
            spanwise_resolution=2,
            chordwise_resolution=10,
        ).run()["CL"]

    lifts = [get_CL(d) for d in (0.03, 0.025, 0.02)]
    assert lifts == sorted(lifts)
    assert lifts[2] == pytest.approx(lifts[1], rel=0.002)


def test_lift_does_not_depend_on_the_size_of_the_wing():
    """
    The bound vortices have a core of `vortex_core_radius`. It was about 7e-5 m whatever this was, as it smoothed an
    area by a length, so that short panels lost part of their own influence: with a chord of 2 cm and 30 panels along it,
    CL was 1.4% too high.
    """

    def get_CL(chord):
        airfoil = asb.Airfoil("naca0012")
        xsecs = [asb.WingXSec([0, y, 0], chord, airfoil=airfoil) for y in (0, 4 * chord)]
        airplane = asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=xsecs)], s_ref=8 * chord**2)
        return asb.VortexLatticeMethod(
            airplane, asb.OperatingPoint(velocity=10, alpha_deg=5), spanwise_resolution=4, chordwise_resolution=30
        ).run()["CL"]

    assert get_CL(0.02) == pytest.approx(get_CL(1), rel=1e-6)


@pytest.mark.parametrize("symmetric", [False, True])
def test_flat_plate(symmetric):
    """
    A wing with an aspect ratio of 10, drawn as one piece or as two halves. Compare with AVL 3.40 on a fine lattice
    (8 x 40 panels).
    """
    span = 10
    xsecs = [
        asb.WingXSec([0, y, 0], chord=1, airfoil=asb.Airfoil("naca0008"))
        for y in (0, span / 2 if symmetric else span)
    ]
    aero = asb.VortexLatticeMethod(
        airplane=asb.Airplane(wings=[asb.Wing(symmetric=symmetric, xsecs=xsecs)]),
        op_point=asb.OperatingPoint(alpha_deg=10),
    ).run()
    assert aero["CL"] == pytest.approx(0.8361, rel=1e-3)
    assert aero["CD"] == pytest.approx(0.02342, rel=2e-3)


def _airplane_with_tail():
    """A wing with sweep, twist, camber and an aileron, and a tail."""
    airfoil = asb.Airfoil("naca2412")
    return asb.Airplane(
        xyz_ref=[0.3, 0, 0.1],
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, 0, 0], chord=1, twist_deg=2, airfoil=airfoil
                    ),
                    asb.WingXSec(
                        xyz_le=[0.2, 2, 0.1],
                        chord=0.8,
                        airfoil=airfoil,
                        control_surfaces=[
                            asb.ControlSurface(symmetric=False, deflection_deg=5)
                        ],
                    ),
                    asb.WingXSec(xyz_le=[0.5, 4, 0.3], chord=0.5, airfoil=airfoil),
                ],
            ),
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[4, 0, 0.5], chord=0.5, airfoil=airfoil),
                    asb.WingXSec(xyz_le=[4.1, 1, 0.5], chord=0.4, airfoil=airfoil),
                ],
            ),
        ],
    )


def _assert_equal_to_loop(vectorized, loop):
    """Compare results at an array of operating points with a list of results at each of them."""
    for key in loop[0]:
        expected = onp.array([onp.array(aero[key], dtype=float) for aero in loop])
        assert onp.array(vectorized[key], dtype=float) == pytest.approx(
            expected, rel=1e-8, abs=1e-8
        ), key


@pytest.mark.parametrize("derivatives", [False, True])
def test_vectorized_operating_point_equals_loop(derivatives):
    """All quantities of the operating point may be arrays. Scalars among them are shared."""
    op_point = asb.OperatingPoint(
        atmosphere=asb.Atmosphere(altitude=onp.linspace(0, 5000, 4)),
        velocity=onp.linspace(20, 30, 4),
        alpha_deg=onp.linspace(-5, 10, 4),
        beta_deg=onp.linspace(-3, 3, 4),
        p=onp.linspace(-1, 1, 4),
        q=0.3,
    )

    def analyze(op_point):
        vlm = asb.VortexLatticeMethod(
            _airplane_with_tail(),
            op_point,
            spanwise_resolution=2,
            chordwise_resolution=3,
        )
        return vlm.run_with_stability_derivatives() if derivatives else vlm.run()

    _assert_equal_to_loop(analyze(op_point), [analyze(op_point[i]) for i in range(4)])


def test_vectorized_operating_point_in_opti():
    """Find the angles of attack for three lift coefficients, with one analysis."""
    airplane = _airplane_with_tail()
    options: dict[str, Any] = dict(spanwise_resolution=2, chordwise_resolution=2)

    opti = asb.Opti()
    alpha = opti.variable(init_guess=onp.zeros(3))
    aero = asb.VortexLatticeMethod(
        airplane, asb.OperatingPoint(velocity=20, alpha_deg=alpha), **options
    ).run()
    opti.subject_to(aero["CL"] == [0.2, 0.4, 0.6])
    sol = opti.solve(verbose=False)

    check = asb.VortexLatticeMethod(
        airplane, asb.OperatingPoint(velocity=20, alpha_deg=sol(alpha)), **options
    ).run()
    assert check["CL"] == pytest.approx([0.2, 0.4, 0.6])
    assert sol(aero["Cm"]) == pytest.approx(check["Cm"])


def test_vectorized_operating_point_errors():
    """What needs a single operating point says so; a wake along the wind of each point runs once for each, as alone."""
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=onp.array([0.0, 5.0]))
    vlm = asb.VortexLatticeMethod(
        _airplane_with_tail(), op_point, spanwise_resolution=1, chordwise_resolution=1
    )
    vlm.run()
    with pytest.raises(ValueError, match="single operating point"):
        vlm.get_velocity_at_points(onp.zeros((1, 3)))

    vlm.align_trailing_vortices_with_wind = True
    for run in ("run", "run_with_stability_derivatives"):
        aligned = getattr(vlm, run)()
        for i in range(2):
            alone = asb.VortexLatticeMethod(_airplane_with_tail(), op_point[i], spanwise_resolution=1, chordwise_resolution=1,
                                            align_trailing_vortices_with_wind=True)  # fmt: skip
            assert aligned["CL"][i] == pytest.approx(getattr(alone, run)()["CL"], rel=1e-12)


@pytest.mark.parametrize("name", ["velocity", "alpha_deg", "p"])
@pytest.mark.parametrize("align_trailing_vortices_with_wind", [False, True])
def test_operating_point_with_an_array_of_length_1(
    name, align_trailing_vortices_with_wind
):
    """The results are arrays of length 1, and the flow field works as for a scalar."""
    state = {"velocity": 20.0, "alpha_deg": 5.0, "p": 0.1}

    def analyze(state):
        vlm = asb.VortexLatticeMethod(
            _airplane_with_tail(),
            asb.OperatingPoint(**state),
            spanwise_resolution=1,
            chordwise_resolution=2,
            align_trailing_vortices_with_wind=align_trailing_vortices_with_wind,
        )
        aero = vlm.run_with_stability_derivatives(beta=False, q=False, r=False)
        return aero, vlm.get_velocity_at_points(onp.array([[1, 2, 3], [4, 5, 6]]))

    aero, velocities = analyze(state)
    array_aero, array_velocities = analyze({**state, name: onp.array([state[name]])})
    for key in ["CL", "CD", "Cma", "x_np"]:
        assert array_aero[key] == pytest.approx(onp.array([aero[key]]))
    assert array_velocities == pytest.approx(velocities)


def test_stability_derivatives_share_one_influence_matrix(monkeypatch):
    """The analysis computes the influences at the collocation points and at the vortices only once."""
    calls = []
    original = asb.VortexLatticeMethod._compute_influences
    monkeypatch.setattr(
        asb.VortexLatticeMethod,
        "_compute_influences",
        lambda self, *args: calls.append(1) or original(self, *args),
    )
    asb.VortexLatticeMethod(
        _airplane_with_tail(),
        asb.OperatingPoint(velocity=20),
        spanwise_resolution=1,
        chordwise_resolution=1,
    ).run_with_stability_derivatives()
    assert len(calls) == 2


@pytest.mark.parametrize(
    "options, beta_deg, is_mirrored",
    [
        ({}, 3, True),
        ({"align_trailing_vortices_with_wind": True}, 0, True),
        ({"align_trailing_vortices_with_wind": True}, 3, False),  # The wakes are no mirror images
        ({"ground_effect_height": -1.0}, 0, True),
    ],
)
def test_influences_on_left_halves_are_mirror_images(monkeypatch, options, beta_deg, is_mirrored):
    """
    The influences on the left halves of symmetric wings, which are mirrored from those on the right halves, are those
    computed there, with the cores of the panels, a compressible flow, an aileron, a roll rate, and a fin, which is not
    mirrored. Only sideslip with the wakes along the wind makes the wakes of the two halves no mirror images.
    """
    airplane = _airplane_with_tail()
    airplane.wings = [
        *airplane.wings,
        asb.Wing(
            symmetric=False,
            xsecs=[
                asb.WingXSec(xyz_le=[4, 0, 0.5], chord=0.6),
                asb.WingXSec(xyz_le=[4.3, 0, 1.3], chord=0.4),
            ],
        ),
    ]
    vlm = asb.VortexLatticeMethod(
        airplane,
        asb.OperatingPoint(velocity=150, alpha_deg=5, beta_deg=beta_deg, p=0.2),
        spanwise_resolution=3,
        chordwise_resolution=2,
        **options,
    )
    vlm.run()
    assert (vlm._get_mirror_images() is not None) == is_mirrored
    mach = vlm.op_point.mach()
    mirrored = [vlm._compute_influences_on_panels(points, mach) for points in (vlm.collocation_points, vlm.vortex_centers)]
    monkeypatch.setattr(asb.VortexLatticeMethod, "_get_mirror_images", lambda self: None)
    for points, influences in zip((vlm.collocation_points, vlm.vortex_centers), mirrored):
        computed = vlm._compute_influences_on_panels(points, mach)
        scale = max(onp.max(onp.abs(x)) for x in computed)
        for a, b in zip(influences, computed):
            assert a == pytest.approx(b, rel=0, abs=1e-13 * scale)


def _airplane_above_ground():
    """A tapered wing, a tail and a fin, all without twist."""
    airfoil = asb.Airfoil("naca2412")

    def make_wing(root, tip, symmetric=True):
        return asb.Wing(
            symmetric=symmetric,
            xsecs=[
                asb.WingXSec(xyz_le=xyz_le, chord=chord, airfoil=airfoil)
                for xyz_le, chord in (root, tip)
            ],
        )

    return asb.Airplane(
        xyz_ref=[0.5, 0, 0],
        s_ref=7.2,
        c_ref=0.9,
        b_ref=8,
        wings=[
            make_wing(([0, 0, 0], 1.2), ([0.6, 4, 0.2], 0.6)),
            make_wing(([4, 0, 0.5], 0.6), ([4.2, 1.2, 0.5], 0.4)),
            make_wing(([4, 0, 0.5], 0.6), ([4.3, 0, 1.4], 0.4), symmetric=False),
        ],
    )


@pytest.mark.parametrize(
    "options, avl",
    [
        ({}, {"CL": 0.6615, "CD": 0.01673, "Cm": -0.2824}),
        (
            dict(ground_effect_height=-0.5),
            {"CL": 0.7752, "CD": 0.01229, "Cm": -0.3590},
        ),
        (
            dict(ground_effect_height=-1.5),
            {"CL": 0.7009, "CD": 0.01427, "Cm": -0.3162},
        ),
        (
            dict(free_surface_height=1.8),
            {"CL": 0.6091, "CD": 0.01828, "Cm": -0.2358},
        ),
        (
            dict(free_surface_height=3.0),
            {"CL": 0.6351, "CD": 0.01778, "Cm": -0.2609},
        ),
    ],
)
def test_ground_effect_and_free_surface_match_avl(options, avl):
    """
    From AVL 3.40 runs with a fine lattice of 8 x 25 panels on each section (CLAF = 1), with iZsym = 1
    (ground) or -1 (free surface). The drag is that from the wake (the "Trefftz plane").
    """
    aero = asb.VortexLatticeMethod(
        _airplane_above_ground(),
        asb.OperatingPoint(velocity=10, alpha_deg=5),
        chordwise_resolution=6,
        **options,
    ).run()
    assert aero["CL"] == pytest.approx(avl["CL"], rel=0.007)
    assert aero["CD"] == pytest.approx(avl["CD"], rel=0.01)
    assert aero["Cm"] == pytest.approx(avl["Cm"], abs=0.011)


def test_ground_effect_equals_a_mirrored_pair_of_airplanes():
    """
    At zero angle of attack, a second airplane, mirrored about the ground, acts like the ground. The mirror image of a
    wing is upside down, so its airfoil is, too. That of the fin is not: drawn downward, it is still the same fin, with
    the upper side of its airfoil on the right. (In 4.x, a fin drawn downward was turned over, so its airfoil was, too.)
    """
    airplane = _airplane_above_ground()
    height = -1.0
    coordinates = asb.Airfoil("naca2412").coordinates
    assert coordinates is not None
    mirrored_airfoil = asb.Airfoil(
        name="Mirrored airfoil", coordinates=coordinates[::-1] * [1, -1]
    )
    mirrored_wings = [
        asb.Wing(
            symmetric=wing.symmetric,
            xsecs=[
                asb.WingXSec(
                    xyz_le=xsec.xyz_le * [1, 1, -1] + [0, 0, 2 * height],
                    chord=xsec.chord,
                    airfoil=mirrored_airfoil if wing.symmetric else xsec.airfoil,
                )
                for xsec in wing.xsecs
            ],
        )
        for wing in airplane.wings
    ]
    options: dict[str, Any] = dict(
        op_point=asb.OperatingPoint(velocity=10),
        spanwise_resolution=3,
        chordwise_resolution=3,
    )
    alone = asb.VortexLatticeMethod(
        airplane, ground_effect_height=height, **options
    )
    pair = asb.VortexLatticeMethod(
        asb.Airplane(wings=[*airplane.wings, *mirrored_wings], xyz_ref=airplane.xyz_ref),
        **options,
    )
    alone.run()
    pair.run()
    n = len(alone.forces_geometry)
    for forces in (
        pair.forces_geometry[:n],
        pair.forces_geometry[n:] * [1, 1, -1],
    ):
        # Between two wings, the vortices have slightly wider cores than between a wing and its image. And the
        # drag that a wing causes by itself comes from its wake. This includes that of its image in the ground,
        # but not that of the other airplane.
        assert onp.max(onp.abs(alone.forces_geometry)) > 0.1
        assert forces == pytest.approx(alone.forces_geometry, abs=3e-5)

    # There is no flow through the ground.
    points = onp.array([[0, 0, height], [1, 2, height], [5, -1, height]])
    assert alone.get_induced_velocity_at_points(points)[:, 2] == pytest.approx(0)


@pytest.mark.parametrize(
    "root, joint, tip",
    [
        [(0, 0, 0, 1.2), (2.8, 4, 0, 0.6), (3.5, 4.1, 0.8, 0.3)],  # A winglet
        [(0, 0, 0, 2), (1, 0.8, 0, 1), (1.6, 4, 0, 0.6)],  # A glove
    ],
)
def test_wings_that_touch_count_as_one_wing(root, joint, tip):
    """
    A wing may be drawn as one `Wing`, or as two that touch. Each of these two has a strong vortex where they
    touch, so only the sum of their drags is accurate.
    """
    one = _run_wings([root, joint, tip])
    two = _run_wings([root, joint], [joint, tip])
    assert two["CL"] == pytest.approx(one["CL"], rel=0.005)
    assert two["CD"] == pytest.approx(one["CD"], rel=0.012)


def _run_wings(*wings, beta=0, **kwargs):
    """Analyze some symmetric wings, each a list of cross-sections (x, y, z, chord)."""
    return asb.VortexLatticeMethod(
        asb.Airplane(
            wings=[
                asb.Wing(
                    symmetric=True,
                    xsecs=[
                        asb.WingXSec(
                            xyz_le=[x, y, z],
                            chord=chord,
                            airfoil=asb.Airfoil("naca2412"),
                        )
                        for x, y, z, chord in xsecs
                    ],
                )
                for xsecs in wings
            ],
            s_ref=8,
            c_ref=1,
            b_ref=8,
        ),
        asb.OperatingPoint(velocity=40, alpha_deg=5, beta_deg=beta),
        chordwise_resolution=4,
        **kwargs,
    ).run()


def test_gap_between_a_wing_and_its_winglet():
    """
    The drag must not jump when the gap opens: an optimizer would see it, and coordinates may be rounded. The
    winglet is shorter than the tip of the wing, and touches it neither at the leading nor at the trailing edge.
    """

    def get_drag(gap, span=4):
        return _run_wings(
            [(0, 0, 0, 1.2), (0.6, span, 0, 0.6)],
            [(0.7, span, gap, 0.4), (1.3, span + 0.1, 0.8 + gap, 0.3)],
        )["CD"]

    touching = get_drag(0)
    assert get_drag(1e-5) == pytest.approx(touching, rel=1e-3)
    assert get_drag(1e-3) == pytest.approx(touching, rel=0.02)

    opti = asb.Opti()
    drag = get_drag(gap=opti.parameter(value=0), span=opti.parameter(value=4))
    assert opti.value(drag) == pytest.approx(touching, rel=1e-6)


def test_joint_is_smooth():
    """
    How well a winglet is joined to the wing changes smoothly with the geometry, and its derivatives are exact in an
    optimization and in PyTorch: as the winglet's chord stops overlapping the tip's by 10%, too, where the slope of the drag by
    x had a kink (0.0017 on one side, 0.0032 on the other).
    """
    torch = pytest.importorskip("torch")

    def get_drag(x):
        return _run_wings(
            [(0, 0, 0, 1.2), (0.6, 4, 0, 0.6)],
            [(x, 4, 0, 0.4), (x + 0.6, 4.1, 0.8, 0.3)],
        )["CD"]

    step = 1e-6
    for x0 in (1.16 - 1e-4, 1.16, 1.16 + 1e-4):
        expected = (get_drag(x0 + step) - get_drag(x0 - step)) / (2 * step)
        opti = asb.Opti()
        x = opti.variable(init_guess=x0)
        assert opti.value(np.gradient_of(get_drag, x)) == pytest.approx(expected, rel=1e-4)
        x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
        (slope,) = torch.autograd.grad(get_drag(x), x)
        assert float(slope) == pytest.approx(expected, rel=1e-4)


def test_closeness_to_both_sides_at_once():
    """
    `_get_closeness()` measures the sections of both sides of a symmetric wing in one array: bit for bit what each side
    gives on its own, combined by `_combine()`, for a fin's root near the wing's root and for a place on one side only.
    """
    from aerosandbox.aerodynamics.aero_3D.spanwise_loads import _get_closeness, _get_sections
    from aerosandbox.aerodynamics.aero_3D.sweep_theory import _combine

    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1, airfoil=asb.Airfoil("naca0012")),
            asb.WingXSec(xyz_le=[0.1, 1, 0.05], chord=0.8, airfoil=asb.Airfoil("naca0012")),
            asb.WingXSec(xyz_le=[0.3, 2, 0.2], chord=0.5, airfoil=asb.Airfoil("naca0012")),
        ],
    )
    groups = [_get_sections(wing, (side,)) for side in (1, -1)]
    for place in [(0.3, 0.003, 0.04, 0.7), (0.15, 1.2, 0.11, 0.6)]:
        for compare_chords in (True, False):
            expected = _combine(_get_closeness(place, group, compare_chords) for group in groups)
            assert _get_closeness(place, groups, compare_chords) == expected
            assert 0 < expected < 1


def test_joint_is_smooth_where_it_passes_the_end_of_a_section():
    """
    The same, where the winglet's chord overlaps the tip's by only 5% of it, and its root passes the tip along the span:
    the end of the section of the wing, where the closest point stops. The slope had a kink there.
    """
    torch = pytest.importorskip("torch")

    def get_drag(y):
        return _run_wings(
            [(0, 0, 0, 1.2), (0.6, 4, 0, 0.6)],
            [(1.18, y, 0, 0.4), (1.78, y + 0.1, 0.8, 0.3)],
        )["CD"]

    step = 1e-6
    for y0 in (4 - 1e-4, 4.0, 4 + 1e-4):
        expected = (get_drag(y0 + step) - get_drag(y0 - step)) / (2 * step)
        opti = asb.Opti()
        y = opti.variable(init_guess=y0)
        assert opti.value(np.gradient_of(get_drag, y)) == pytest.approx(expected, rel=1e-4)
        y = torch.tensor(y0, dtype=torch.float64, requires_grad=True)
        (slope,) = torch.autograd.grad(get_drag(y), y)
        assert float(slope) == pytest.approx(expected, rel=1e-4)


def test_fin_slides_along_a_wing():
    """The lift must not jump when a trailing vortex of the fin crosses a control point of the wing."""
    aeros = [
        _run_wings(
            [(0, 0, 0, 1.2), (0.6, 4, 0, 0.6)],
            [(0.15 * y, y, 0, 1.2 - 0.15 * y), (0.15 * y + 0.5, y, 1, 0.4)],
            beta=5,
        )
        for y in np.linspace(1.5, 2.5, 21)
    ]
    # The smooth solid cores (`_get_solid_core_factor()`) let CL ripple by 0.014 here (0.0058 with the kinked cores of
    # Rankine vortices): the cost of a core without kinks, which ends at the nearer edge of a strip.
    for key, scatter in (("CL", 0.015), ("CD", 0.0008)):
        values = [aero[key] for aero in aeros]
        assert max(values) - min(values) < scatter

    # With 5 strips, a control point of the wing is at y = 2. The bound vortices at the root of the fin pass
    # through it.
    CLs = [
        _run_wings(
            [(0, 0, 0, 1.2), (0.6, 4, 0, 0.6)],
            [(0.3, y, 0, 0.9), (0.8, y, 1, 0.4)],
            spanwise_resolution=5,
        )["CL"]
        for y in (1.999, 1.999999, 2, 2.000001, 2.001)
    ]
    assert max(CLs) - min(CLs) < 0.001


@pytest.mark.parametrize(
    "wings, message",
    [
        ([[(0, 0, 0), (0, 4, 0)], [(0, 2, 0), (0, 2, 1)]], "2 m from the nearest"),
        ([[(0, 0, 0), (0, 2, 0), (0, 4, 0)], [(0, 2, 0.06), (0, 2, 1)]], "gap of 0.06"),
        ([[(0, 0, 0), (0, 4, 0)], [(-0.5, 0, 0), (-0.5, 1, 0)]], "overlap"),  # A strake
        ([[(0, 0, 0), (0, 4, 0)], [(0.8, 1, 0), (0.8, 3, 0)]], "overlap"),  # A flap
        ([[(0, 0, 0), (0, 4, 0)], [(0, 4, 0.02), (0.3, 4, 1)]], "gap"),  # A winglet
        ([[(0, 0, 0), (0, 2, 0), (0, 4, 0)], [(0, 2, 0), (0, 2, 1)]], None),  # A fin
        ([[(0, 0, 0), (0, 4, 0)], [(0, 4, 0), (0.3, 4, 1)]], None),  # A winglet
        ([[(0, 0, 0), (0, 4, 0)], [(0, 0, 0.1), (0, 4, 0.1)]], None),  # A close biplane
        ([[(0, 0, 0), (0, 4, 0)], [(5, 0, 0), (5, 1, 0)]], None),  # A tail in the wake
        ([[(0, 0, 1), (0, 1, 1)], [(0, 0, 0), (0, 0, 2)]], None),  # A cruciform tail
    ],
)
def test_warnings_about_joints(wings, message):
    """
    A lattice only sees the joint between a wing and a fin well if both have a cross-section there, and the fin
    stands on the wing. Where the fin is joined to the wing, as the analysis sees it, a cross-section far along the
    span from its root is missing, and a fin above the wing has a gap, also at a cross-section. (The two halves of a
    cruciform tail have no strong vortex there.) And the lattices of two wings must not overlap.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _run_wings(*[[(*xyz_le, 1) for xyz_le in xsecs] for xsecs in wings])
    messages = [str(warning.message) for warning in caught]
    if message is None:
        assert not messages
    else:
        assert len(messages) == 1 and message in messages[0]


@pytest.mark.parametrize("y, symmetric", [(2, True), (-2, True), (2, False)])
def test_warning_about_a_single_fin_on_either_side(y, symmetric):
    """The cross-sections of the wing on its mirrored side count, too."""

    def make_wing(*yz, symmetric):
        airfoil = asb.Airfoil("naca0008")
        xsecs = [asb.WingXSec([0, *x], chord=1, airfoil=airfoil) for x in yz]
        return asb.Wing(symmetric=symmetric, xsecs=xsecs)

    def analyze(*wing_yz):
        wing = make_wing(*wing_yz, symmetric=symmetric)
        fin = make_wing([y, 1], [y, 2], symmetric=False)
        asb.VortexLatticeMethod(
            asb.Airplane(wings=[wing, fin]),
            asb.OperatingPoint(velocity=20),
            spanwise_resolution=1,
            chordwise_resolution=1,
        ).run()

    with pytest.warns(UserWarning, match="from the nearest cross-section"):
        analyze([0, 1], [4, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        analyze([0, 1], [2, 1], [4, 1])


def test_tail_in_the_wake_of_the_wing():
    """
    A tail at the same height as the wing lies in its wake. When a trailing vortex passed through a control
    point of the tail, the lift was up to 80% too high. Now it changes smoothly with the span of the tail.
    """
    CLs, CDs = np.array(
        [
            [aero["CL"], aero["CD"]]
            for aero in [
                _run_wings(
                    [(0, 0, 0, 1.2), (0.6, 4, 0, 0.6)],
                    [(4, 0, 0, 0.6), (4.2, span, 0, 0.4)],
                    spanwise_resolution=6,
                )
                for span in np.linspace(1, 1.6, 16)
            ]
        ]
    ).T
    assert np.max(np.abs(np.diff(CLs))) < 0.004
    assert np.max(np.abs(np.diff(CDs))) < 0.0002


@pytest.mark.parametrize(
    "AnalysisClass", [asb.VortexLatticeMethod, asb.LiftingLine, asb.AeroBuildup]
)
def test_inputs_as_casadi_numbers(AnalysisClass):
    """
    Numbers of CasADi, such as those that a CasADi function returns, must work like floats. With CasADi 3.8, NumPy's
    functions convert them to arrays with one column, which does not combine with 1D arrays.
    """
    inputs = dict(
        semispan=4.0, chord=0.6, twist=1.0, x_ref=0.2, velocity=40.0, alpha=3.0
    )

    def get_Cm(semispan, chord, twist, x_ref, velocity, alpha):
        airfoil = asb.Airfoil("naca2412")
        tip = np.array([0.5, semispan, 0])
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec([0, 0, 0], 1, airfoil=airfoil),
                asb.WingXSec(tip, chord, twist_deg=twist, airfoil=airfoil),
            ],
        )
        airplane = asb.Airplane(
            wings=[wing], xyz_ref=[x_ref, 0, 0], s_ref=6.4, c_ref=0.8, b_ref=8
        )
        op_point = asb.OperatingPoint(velocity=velocity, alpha_deg=alpha)
        return AnalysisClass(airplane, op_point).run()["Cm"]

    expected = get_Cm(**inputs)
    for name, value in inputs.items():
        Cm = get_Cm(**{**inputs, name: cas.DM(value)})
        assert Cm == pytest.approx(expected, rel=1e-6)


def test_height_above_ground_as_a_variable():
    """
    Find the height at which the ground halves the drag due to lift, relative to free flight. AVL 3.40
    gives a factor of 0.501 for this wing 0.5 m above the ground, on a fine lattice (8 x 40 panels).
    """
    options: dict[str, Any] = dict(
        airplane=asb.Airplane(wings=_airplane_above_ground().wings[:1]),
        op_point=asb.OperatingPoint(velocity=10, alpha_deg=5),
        spanwise_resolution=3,
        chordwise_resolution=2,
    )
    free = asb.VortexLatticeMethod(**options).run()
    opti = asb.Opti()
    height = opti.variable(init_guess=1, lower=0.05)
    aero = asb.VortexLatticeMethod(
        ground_effect_height=-height, **options
    ).run()
    opti.subject_to(aero["CD"] / aero["CL"] ** 2 == 0.5 * free["CD"] / free["CL"] ** 2)
    sol = opti.solve(verbose=False)
    assert sol(height) == pytest.approx(0.5, abs=0.05)


def test_ground_and_free_surface_errors():
    """
    The height of the ground alone turns it on, as `free_surface_height` does the surface. The deprecated `ground_effect`
    works where it agrees with the height, and raises where it does not.
    """
    options: dict[str, Any] = dict(
        airplane=_airplane_above_ground(), op_point=asb.OperatingPoint(velocity=10)
    )
    CL = asb.VortexLatticeMethod(ground_effect_height=-1, **options).run()["CL"]
    assert CL != pytest.approx(asb.VortexLatticeMethod(**options).run()["CL"], rel=1e-3)
    with pytest.warns(DeprecationWarning, match="leave it out"):
        assert asb.VortexLatticeMethod(ground_effect=True, ground_effect_height=-1, **options).run()["CL"] == CL
    with pytest.raises(ValueError, match="`ground_effect_height`"):
        asb.VortexLatticeMethod(ground_effect=True, **options)
    with pytest.raises(ValueError, match="`ground_effect=False` and a `ground_effect_height` disagree"):
        asb.VortexLatticeMethod(ground_effect=False, ground_effect_height=-1, **options)
    with pytest.raises(ValueError, match="below the ground"):
        asb.VortexLatticeMethod(ground_effect_height=0.1, **options).run()
    with pytest.raises(ValueError, match="`free_surface_height`"):
        asb.VortexLatticeMethod(free_surface_height=1, **options).run()
    with pytest.raises(ValueError, match="together"):
        asb.VortexLatticeMethod(
            ground_effect_height=-1,
            free_surface_height=2,
            **options,
        )


def test_flow_from_behind_warns():
    """
    Where the air meets the trailing edge first, beyond an angle of attack or sideslip of 90 degrees, the lattice gives
    the lift of forward flight, so it warns, saying where. Not in ordinary flight: with a fin, rates and a slipstream.
    """
    airplane = _airplane_with_tail()
    fin = asb.Wing(
        xsecs=[
            asb.WingXSec(xyz_le=[4, 0, 0.5], chord=0.5, airfoil=asb.Airfoil("naca0010")),
            asb.WingXSec(xyz_le=[4.3, 0, 1.3], chord=0.3, airfoil=asb.Airfoil("naca0010")),
        ]
    )
    airplane = asb.Airplane(wings=[*airplane.wings, fin], xyz_ref=airplane.xyz_ref)

    def swirl(points):  # Of a propeller ahead of the left wing: 5 m/s aft and 8 m/s around its axis
        y, z = points[..., 1] + 2, points[..., 2]
        inside = np.exp(-(y**2 + z**2) / 0.5)
        return np.stack([5 * inside, -8 * z * inside, 8 * y * inside], axis=-1)

    def messages(**state):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            asb.VortexLatticeMethod(
                airplane,
                asb.OperatingPoint(velocity=20, **state),
                spanwise_resolution=2,
                chordwise_resolution=2,
                added_velocity=swirl,
            ).run()
        return [str(w.message) for w in caught if "trailing edge first" in str(w.message)]

    assert messages(alpha_deg=12, beta_deg=20, p=0.5, q=0.3, r=-0.4) == []
    assert messages(alpha_deg=-80, beta_deg=-60) == []
    [message] = messages(alpha_deg=175)
    assert re.match(r"VortexLatticeMethod: at (\d+) of \1 panels, the air meets the trailing edge first", message)
    [message] = messages(alpha_deg=np.array([5, 185]))
    assert "in 1 of 2 operating points" in message
    assert len(messages(alpha_deg=5, beta_deg=180)) == 1


@pytest.mark.parametrize(
    "x_tip, mach, avl",
    [
        (0.15, 0.05, {"CL": 0.5410, "CD": 0.01064, "Cm": 0.2631}),
        (0.15, 0.8, {"CL": 0.7636, "CD": 0.02092, "Cm": 0.4388}),
        (2.95, 0.05, {"CL": 0.4808, "CD": 0.00866, "Cm": -0.4565}),
        (2.95, 0.6, {"CL": 0.5398, "CD": 0.01093, "Cm": -0.5168}),
        (2.95, 0.8, {"CL": 0.6094, "CD": 0.01397, "Cm": -0.5915}),
    ],
)
def test_compressibility_matches_avl(x_tip, mach, avl):
    """
    A straight and a swept wing with a tail, from AVL 3.40 runs with a fine lattice of 8 x 25 panels on
    each section (CLAF = 1). The drag is that from the wake (the "Trefftz plane").
    """

    def make_wing(root, tip, airfoil):
        return asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=xyz_le, chord=chord, airfoil=asb.Airfoil(airfoil))
                for xyz_le, chord in (root, tip)
            ],
        )

    airplane = asb.Airplane(
        xyz_ref=[1, 0, 0],
        s_ref=7.2,
        c_ref=0.9,
        b_ref=8,
        wings=[
            make_wing(([0, 0, 0], 1.2), ([x_tip, 4, 0.2], 0.6), "naca2410"),
            make_wing(([4.5, 0, 0.5], 0.6), ([5.3, 1.2, 0.5], 0.4), "naca0010"),
        ],
    )
    aero = asb.VortexLatticeMethod(
        airplane,
        asb.OperatingPoint(
            velocity=mach * asb.Atmosphere().speed_of_sound(), alpha_deg=4
        ),
        chordwise_resolution=6,
    ).run()
    assert aero["CL"] == pytest.approx(avl["CL"], rel=0.005)
    assert aero["CD"] == pytest.approx(avl["CD"], rel=0.015)
    assert aero["Cm"] == pytest.approx(avl["Cm"], abs=0.01)


def test_velocity_gradient_with_compressibility():
    """At high subsonic speed, more speed gives more lift than the dynamic pressure explains."""

    def get_lift(velocity):
        return asb.VortexLatticeMethod(
            _airplane_with_tail(),
            asb.OperatingPoint(velocity=velocity, alpha_deg=2),
            spanwise_resolution=2,
            chordwise_resolution=2,
        ).run()["L"]

    opti = asb.Opti()
    velocity = opti.parameter(value=200)
    gradient = opti.value(cas.jacobian(get_lift(velocity), velocity))
    assert gradient == pytest.approx(
        (get_lift(200.01) - get_lift(199.99)) / 0.02, rel=1e-5
    )
    assert gradient * 200 / get_lift(200.0) > 2.2  # It would be 2 without this effect


def test_supersonic_flow_raises_an_error():
    with pytest.raises(ValueError, match="supersonic"):
        asb.VortexLatticeMethod(
            _airplane_with_tail(), asb.OperatingPoint(velocity=400)
        ).run()


def test_profile_drag_at_low_Reynolds_numbers():
    """
    At a Reynolds number of 55,000, the SD7037 has no lift at -0.7 degrees, but in inviscid flow (and so in
    a vortex lattice), at -3.3 degrees. This used to give the wrong angle of attack, and so too much
    drag here. The drag should be that of the airfoil at the angle of attack that the downwash gives.
    """
    airfoil = asb.Airfoil("sd7037")
    op_point = asb.OperatingPoint(velocity=10, alpha_deg=6)
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                xsecs=[
                    asb.WingXSec([0, y, 0], chord=0.08, airfoil=airfoil) for y in (0, 8)
                ]
            )
        ]
    )  # Almost two-dimensional
    vlm = asb.VortexLatticeMethod(airplane, op_point, include_profile_drag=True)
    aero = vlm.run()
    downwash = aero["D_induced"] / aero["L"]
    expected = airfoil.get_aero_from_neuralfoil(
        alpha_deg=6 - np.degrees(downwash),
        Re=op_point.reynolds(0.08),
        mach=op_point.mach(),
        model_size=vlm.model_size,
    )["CD"]
    qS = op_point.dynamic_pressure() * airplane.s_ref
    assert aero["D_profile"] / qS == pytest.approx(expected, rel=0.03)


def test_profile_drag_without_lift():
    """A symmetric wing without lift has the drag of its airfoil at zero angle of attack."""
    op_point = asb.OperatingPoint(velocity=30)
    airplane = _control_surface_airplane([])
    aero = asb.VortexLatticeMethod(airplane, op_point, include_profile_drag=True).run()
    expected = asb.Airfoil("naca0008").get_aero_from_neuralfoil(
        alpha_deg=0, Re=op_point.reynolds(1), mach=op_point.mach(), model_size="small"
    )["CD"]
    assert aero["CD"] == pytest.approx(expected, rel=1e-6)
    assert aero["D_profile"] == pytest.approx(aero["D"])
    assert aero["D_induced"] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("alpha", [0, 5])
def test_profile_drag_matches_lifting_line(alpha):
    """With ailerons and sweep. The induced drag and the lift must not change."""
    airplane = _airplane_with_tail()
    op_point = asb.OperatingPoint(velocity=40, alpha_deg=alpha)
    options: dict[str, Any] = dict(
        airplane=airplane, op_point=op_point, spanwise_resolution=6
    )
    inviscid = asb.VortexLatticeMethod(**options).run()
    aero = asb.VortexLatticeMethod(include_profile_drag=True, **options).run()
    lifting_line = asb.LiftingLine(**options).run()

    assert aero["D_induced"] == pytest.approx(inviscid["D"])
    assert inviscid["D_induced"] == inviscid["D"] and inviscid["D_profile"] == 0  # All of it, without profile drag
    assert aero["CL"] == pytest.approx(inviscid["CL"], rel=0.005)
    # At zero angle of attack, two thirds of this is profile drag.
    assert aero["CD"] == pytest.approx(lifting_line["CD"], rel=0.1)


def test_profile_drag_against_measurements():
    """
    Wing "2.5-10-44,20" of NACA TN 1270 (R. H. Neely et al., 1947), Table II: a taper ratio of 2.5,
    an aspect ratio of 10, 3.5 degrees of washout, and airfoils from NACA 4420 to 4412. It had a
    minimum drag coefficient of 0.0083 and a maximum lift-to-drag ratio of 31.6.

    NeuralFoil's 2D drag is low here: with measured section data, the same table has a calculated
    minimum of 0.0083, too.
    """
    chord = 1.0  # At the root; the Reynolds number is 3.49e6 at the mean chord of 0.743
    velocity = 3.49e6 / 0.743 * asb.Atmosphere().kinematic_viscosity()
    semispan = 10.05 * 0.7 / 2
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[-0.25, 0, 0], chord=chord, airfoil=asb.Airfoil("naca4420")
                    ),
                    asb.WingXSec(
                        xyz_le=[-0.1, semispan, 0],
                        chord=0.4 * chord,
                        twist_deg=-3.5,
                        airfoil=asb.Airfoil("naca4412"),
                    ),
                ],
            )
        ]
    )  # fmt: skip
    aero = asb.VortexLatticeMethod(
        airplane,
        asb.OperatingPoint(velocity=velocity, alpha_deg=onp.linspace(-4, 8, 25)),
        spanwise_resolution=8,
        chordwise_resolution=4,
        include_profile_drag=True,
    ).run()
    assert onp.min(aero["CD"]) == pytest.approx(0.0083, rel=0.16)
    assert onp.max(aero["CL"] / aero["CD"]) == pytest.approx(31.6, rel=0.12)


def test_profile_drag_gradient_and_derivatives():
    """Compare automatic differentiation, finite differences, and `CDa`."""

    def analyze(alpha, chord=1.0):
        airplane = _airplane_with_tail()
        airplane.parts[0].xsecs[0].chord = chord
        return asb.VortexLatticeMethod(
            airplane,
            asb.OperatingPoint(velocity=20, alpha_deg=alpha),
            spanwise_resolution=2,
            chordwise_resolution=2,
            include_profile_drag=True,
        )

    opti = asb.Opti()
    alpha, chord = opti.parameter(value=6), opti.parameter(value=1.0)
    drag = analyze(alpha, chord).run()["D"]
    by_alpha = opti.value(cas.jacobian(drag, alpha))
    by_chord = opti.value(cas.jacobian(drag, chord))

    def difference(f, x, step):
        return (f(x + step) - f(x - step)) / (2 * step)

    assert by_alpha == pytest.approx(
        difference(lambda a: analyze(a).run()["D"], 6, 1e-3), rel=1e-5
    )
    assert by_chord == pytest.approx(
        difference(lambda c: analyze(6, c).run()["D"], 1, 1e-4), rel=1e-5
    )
    aero = analyze(6).run_with_stability_derivatives(
        beta=False, p=False, q=False, r=False
    )
    assert aero["CDa"] == pytest.approx(
        difference(lambda a: analyze(a).run()["CD"], 6, 1e-3) * np.degrees(1), rel=1e-3
    )


def test_profile_drag_warns_at_stall():
    with pytest.warns(UserWarning, match="stalled"):
        asb.VortexLatticeMethod(
            _control_surface_airplane([]),
            asb.OperatingPoint(velocity=20, alpha_deg=20),
            spanwise_resolution=4,
            chordwise_resolution=2,
            include_profile_drag=True,
        ).run()


def test_profile_drag_warns_at_low_Reynolds_numbers():
    """This wing is not stalled, but has more lift than its airfoil at this Reynolds number."""
    airfoil = asb.Airfoil("sd7037")
    wing = asb.Wing(
        symmetric=True,
        xsecs=[asb.WingXSec([0, y, 0], chord=0.08, airfoil=airfoil) for y in (0, 1)],
    )
    with pytest.warns(UserWarning, match=r"Reynolds number \(5.5e\+04\)"):
        asb.VortexLatticeMethod(
            asb.Airplane(wings=[wing]),
            asb.OperatingPoint(velocity=10, alpha_deg=1),
            include_profile_drag=True,
        ).run()


def _run_wing_with_step(width, x_le=0.0, chord=0.7, twist=0, airfoil="naca4412"):
    """A wing with a chord of 1 m, whose shape changes over a given width, 2 m from the root."""
    return asb.VortexLatticeMethod(
        asb.Airplane(
            wings=[
                asb.Wing(
                    symmetric=True,
                    xsecs=[
                        asb.WingXSec(
                            xyz_le=[x, y, 0],
                            chord=c,
                            twist_deg=t,
                            airfoil=asb.Airfoil(airfoil),
                        )
                        for x, y, c, t in [
                            (0, 0, 1, 0),
                            (0, 2, 1, 0),
                            (x_le, 2 + width, chord, twist),
                            (x_le, 4, chord, twist),
                        ]
                    ],
                )
            ],
            s_ref=7.2,
        ),
        asb.OperatingPoint(velocity=40, alpha_deg=4),
    ).run()


@pytest.mark.parametrize("airfoil", ["naca0012", "naca4412"])
@pytest.mark.parametrize("shape", [{}, dict(x_le=0.1, chord=0.8, twist=-3)])
def test_steps_may_be_short_transitions(shape, airfoil):
    """
    A step in chord, and also in twist, may be drawn as a transition. A width of 1 cm used to give CLs in
    the hundreds.
    """
    step = _run_wing_with_step(0, airfoil=airfoil, **shape)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for width in (0.01, 0.02):
            aero = _run_wing_with_step(width, airfoil=airfoil, **shape)
            assert aero["CL"] == pytest.approx(step["CL"], rel=0.01)
            assert aero["CD"] == pytest.approx(step["CD"], rel=0.015)


def test_very_short_transitions_warn():
    with pytest.warns(UserWarning, match="within a very short span"):
        _run_wing_with_step(0.001)


@pytest.mark.parametrize("subdivisions", [1, 10])
def test_bends_do_not_warn(subdivisions):
    """At the root of a winglet, the airfoils of a wing with incidence turn within a very short span. This is harmless."""
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=xyz_le, chord=1, twist_deg=2, airfoil=asb.Airfoil("naca4412")
            )
            for xyz_le in ([0, 0, 0], [0, 4, 0], [0, 4.14, 0.79])
        ],
    )
    if subdivisions > 1:
        wing = wing.subdivide_sections(subdivisions)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        asb.VortexLatticeMethod(
            asb.Airplane(wings=[wing]),
            asb.OperatingPoint(velocity=40, alpha_deg=4),
            spanwise_resolution=1,
            chordwise_resolution=1,
        ).run()


def test_short_transition_without_warning_matches_avl():
    """
    Just within the limits of the warning, from an AVL 3.40 run with a fine lattice of 8 x 20 panels on
    each section (CLAF = 1).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        aero = _run_wing_with_step(0.2, x_le=0.1, chord=0.8, twist=-3)
    assert aero["CL"] == pytest.approx(0.6020, rel=0.01)
    assert aero["CD"] == pytest.approx(0.01348, rel=0.01)


def test_cambered_swept_wing_in_sideslip_matches_avl():
    """
    A wing with a constant chord, 35 degrees of sweep, an aspect ratio of 8 and a NACA 4412 airfoil,
    from an AVL 3.40 run with a fine lattice of 8 x 40 panels per side (CLAF = 1).
    """
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[y * onp.tan(onp.radians(35)), y, 0],
                        chord=1,
                        airfoil=asb.Airfoil("naca4412"),
                    )
                    for y in (0, 4)
                ],
            )
        ],
        xyz_ref=[0.25, 0, 0],
        s_ref=8,
        c_ref=1,
        b_ref=8,
    )
    aero = asb.VortexLatticeMethod(
        airplane,
        asb.OperatingPoint(velocity=5, beta_deg=8),
    ).run()
    assert aero["CL"] == pytest.approx(0.2902, rel=0.002)
    assert aero["Cl"] == pytest.approx(-0.01525, rel=0.005)
    assert aero["Cm"] == pytest.approx(-0.4805, rel=0.007)


def test_stability_derivatives_of_a_subclass_with_its_own_run():
    """`run_with_stability_derivatives()` uses the `run()` of a subclass, such as one that corrects the lift."""

    class CorrectedVLM(asb.VortexLatticeMethod):
        def run(self):
            aero = super().run()
            aero["CL"] = 1.5 * aero["CL"]
            return aero

    def get_aero(analysis):
        return analysis(
            _airplane_with_tail(),
            asb.OperatingPoint(velocity=20, alpha_deg=3),
            spanwise_resolution=2,
            chordwise_resolution=2,
        ).run_with_stability_derivatives(p=False, r=False)

    aero, corrected = get_aero(asb.VortexLatticeMethod), get_aero(CorrectedVLM)
    for key in ("CL", "CLa", "CLq"):
        assert corrected[key] == pytest.approx(1.5 * aero[key], rel=1e-4), key
    for key in ("CD", "Cma", "Cnb"):
        assert corrected[key] == pytest.approx(aero[key], rel=1e-4), key


def test_run_with_stability_derivatives_zero_division_guard():
    """
    If a (degenerate) configuration produces exactly-zero CLa or CYb, the neutral-point computations in
    run_with_stability_derivatives should return NaN, rather than raising ZeroDivisionError or returning
    +/-inf. (This matches the behavior of the AeroBuildup and LiftingLine implementations.)
    """

    class MockZeroLiftSlopeVLM(asb.VortexLatticeMethod):
        """
        A mock analysis with exactly-zero lift-slope and sideforce-slope (CLa == 0, CYb == 0), but
        nonzero moment derivatives (Cma != 0, Cnb != 0) -- so an unguarded division would produce
        +/-inf (or ZeroDivisionError) in the neutral-point computations.
        """

        def run(self):
            return {
                "CL": 0.0,
                "CD": 0.0,
                "CY": 0.0,
                "Cl": 0.0,
                "Cm": -0.01 * self.op_point.alpha_deg,
                "Cn": 0.01 * self.op_point.beta_deg,
            }

    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, 0, 0], chord=1, airfoil=asb.Airfoil("naca0012")
                    ),
                    asb.WingXSec(
                        xyz_le=[0, 5, 0], chord=1, airfoil=asb.Airfoil("naca0012")
                    ),
                ],
            )
        ],
        s_ref=10.0,
        c_ref=1.0,
        b_ref=10.0,
    )

    vlm = MockZeroLiftSlopeVLM(
        airplane=airplane,
        op_point=asb.OperatingPoint(velocity=10),
    )
    aero = vlm.run_with_stability_derivatives()  # Should not raise

    assert onp.isnan(aero["x_np"])
    assert onp.isnan(aero["x_np_lateral"])


def test_analysis_saved_with_an_older_version():
    """
    `asb.load(allow_pickle=True)` restores the attributes that an analysis had, so one from 4.2 lacks those that came
    with 4.3. It has to work anyway, with the defaults for these.
    """
    analysis = asb.VortexLatticeMethod(
        _airplane_with_tail(),
        asb.OperatingPoint(velocity=20, alpha_deg=3),
        spanwise_resolution=2,
        chordwise_resolution=2,
    )
    CL = analysis.run()["CL"]
    for name in (
        "ground_effect",
        "ground_effect_height",
        "free_surface_height",
        "include_profile_drag",
        "_strips",
        "_strip_centers",
        "_panels_per_strip",
        "_wing_indices",
        "_left_wake_vertices",
        "_right_wake_vertices",
    ):
        delattr(analysis, name)

    # Each copy has the attributes that a file from 4.2 restores.
    assert analysis.copy().run()["CL"] == CL
    aero = analysis.copy().run_with_stability_derivatives()
    assert aero["CL"] == pytest.approx(CL)
    assert len(analysis.copy().get_spanwise_loads()["CL"]) == 4
    velocities = analysis.copy().get_velocity_at_points(np.array([[0, 0, 5.0]]))
    assert velocities.shape == (1, 3)
    assert analysis.copy().trace_streamlines().shape[-1] == 3


@pytest.mark.parametrize("y_root, warns", [(0.17e-3, True), (0, False), (0.3, False)])
def test_warning_about_a_root_that_misses_its_mirror_image(y_root, warns):
    """
    The root of a symmetric wing 0.17 mm off the plane of symmetry leaves a gap of 0.34 mm (0.17% of its chord) between
    the halves, which the lattice can't resolve: it warns, naming the line that ran the analysis. On the plane, or 0.3 m
    from it, as on each side of a fuselage, it doesn't.
    """

    def analyze():
        _run_wings([(0, y_root, 0, 0.2), (0, y_root + 1, 0, 0.2)], spanwise_resolution=2)

    if warns:
        with pytest.warns(UserWarning, match=r"0\.34 mm .* mirror image.*y = 0") as caught:
            analyze()
        assert [w.filename for w in caught if "mirror image" in str(w.message)] == [__file__]
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            analyze()
        assert not [w for w in caught if "mirror image" in str(w.message)]


def test_fine_strips_at_a_tip():
    """
    Cosine strips at the tip, much narrower than the 7e-5 m to which the core of a trailing vortex used to widen one
    chord behind the wing: at 256 strips, the last one's lift had the wrong sign; at 512, CL was 0.21, and at 1024, -181.
    Now the lift of the strips falls smoothly to the tip, and CL converges.
    """
    airplane = asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=[
        asb.WingXSec([0, y, 0], 0.25, airfoil=asb.Airfoil("naca0010")) for y in (0, 1.0)])])  # fmt: skip

    def analyze(spanwise_resolution):
        vlm = asb.VortexLatticeMethod(
            airplane, asb.OperatingPoint(velocity=15, alpha_deg=5),
            spanwise_resolution=spanwise_resolution, chordwise_resolution=8,
        )  # fmt: skip
        return vlm.run()["CL"], np.asarray(vlm.get_spanwise_loads()["CL"])

    coarse, _ = analyze(64)
    CL, strips = analyze(256)
    assert CL == pytest.approx(coarse, rel=2e-3)
    tip = strips[-8:]  # From inboard to the tip
    assert np.all(tip > 0) and np.all(np.diff(tip) < 0)


@pytest.mark.parametrize("gap", [1e-3, 0.05])
def test_warning_about_wings_close_above_each_other(gap):
    """
    Two wings of 1 m chord one above the other, whose strips don't line up: below a gap of about a fifth of a panel's
    chord, the lattice can't tell their circulations apart, and CL is far off (-380 at 1 mm here; 4.6.2 and 5.0 before
    this core were as far off, in other cases). The lattice says so up to a gap of 7% of the chord.
    """
    airfoil = asb.Airfoil("naca0012")
    wings = [
        asb.Wing(symmetric=True, xsecs=[asb.WingXSec([0, y, z], 1, airfoil=airfoil) for y in ys])
        for ys, z in (((0, 2, 4), 0), ((0, 4), gap))
    ]
    analysis = asb.VortexLatticeMethod(
        asb.Airplane(wings=wings), asb.OperatingPoint(velocity=20, alpha_deg=5), spanwise_resolution=2, chordwise_resolution=3
    )
    with pytest.warns(UserWarning, match="overlap in the same plane"):
        analysis.run()
