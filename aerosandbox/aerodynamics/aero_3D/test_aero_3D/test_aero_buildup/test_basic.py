import functools
from typing import Any

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D.horseshoe_loads import (
    _compute_chordwise_leg_loads,
    _get_points_on_strip,
)
from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.airfoils import (
    AirfoilWithMoment,
    AirfoilWithoutMoment,
)
from aerosandbox.optimization._casadi_engine import from_casadi, to_casadi
import casadi as cas
import pytest


def make_whole_airplane(mirrored=False) -> asb.Airplane:
    """Make an airplane with a fuselage, deflected control surfaces, and a wing on one side. Or its mirror image."""
    side = -1 if mirrored else 1
    airplane = make_airplane_with_control_surfaces(
        aileron=5 * side, elevator=-3, rudder=4 * side
    )
    strut = [
        asb.WingXSec(
            xyz_le=[0.1, side * y, -1], chord=0.4, airfoil=asb.Airfoil("naca2412")
        )
        for y in (1, 2.5)
    ]
    airplane.parts.append(asb.Wing(xsecs=strut[::side]))  # From left to right
    airplane.fuselages = [
        asb.Fuselage(
            xsecs=[
                asb.FuselageXSec(xyz_c=[x, 0, 0], radius=radius)
                for x, radius in [(-1, 0), (0, 0.3), (2, 0.3), (5, 0.1)]
            ]
        )
    ]
    return airplane


def test_totals_and_axes():
    """The totals are the sums of the parts, in all axes, and moments move with the reference point."""
    airplane = make_whole_airplane()
    op_point = asb.OperatingPoint(velocity=270, alpha_deg=4, beta_deg=5)
    aero = asb.AeroBuildup(airplane, op_point).run()
    components = aero["wing_aero_components"] + aero["fuselage_aero_components"]
    assert len(components) == 5

    ### Forces and moments: those of the components have no induced drag, which acts along the wind
    sa, ca, sb, cb = np.sind(4), np.cosd(4), np.sind(5), np.cosd(5)
    wind_g = np.array([ca * cb, -sb, sa * cb])  # Where the air goes, in geometry axes
    F_g = sum(np.array(comp.F_g) for comp in components)
    assert np.array(aero["F_g"]) == pytest.approx(F_g + aero["D_induced"] * wind_g)
    for key in ("L", "Y"):
        assert aero[key] == pytest.approx(
            sum(getattr(comp, key) for comp in components)
        )
    assert aero["D_profile"] == pytest.approx(sum(comp.D for comp in components))
    assert aero["D"] == pytest.approx(aero["D_profile"] + aero["D_induced"])
    assert aero["D"] == pytest.approx(np.array(aero["F_g"]) @ wind_g)
    assert 0 < aero["D_wave"] < aero["D_profile"]
    assert aero["D_wave"] == pytest.approx(sum(comp.D_wave for comp in components))
    wing = components[0]
    for i in range(3):
        strips = [force[i] for force, _ in wing.sectional_loads]
        assert sum(strips) == pytest.approx(wing.F_g[i])

    ### Body axes point forward, right and down, and geometry axes back, right and up
    for forces, moments in [
        ((aero["F_g"], aero["F_b"], aero["F_w"]), (aero["M_g"], aero["M_b"], aero["M_w"])),
        ((wing.F_g, wing.F_b, wing.F_w), (wing.M_g, wing.M_b, wing.M_w)),
    ]:  # fmt: skip
        for in_g, in_b, in_w in (forces, moments):
            in_g, in_b, in_w = np.array(in_g), np.array(in_b), np.array(in_w)
            assert in_b == pytest.approx(in_g * [-1, 1, -1])
            assert in_w[0] == pytest.approx(-in_g @ wind_g)
            assert in_w[2] == pytest.approx(ca * in_b[2] - sa * in_b[0])
            assert np.linalg.norm(in_w) == pytest.approx(np.linalg.norm(in_g))
    assert [wing.l_b, wing.m_b, wing.n_b] == list(wing.M_b)

    ### Coefficients
    qS = op_point.dynamic_pressure() * airplane.s_ref
    c, b = airplane.c_ref, airplane.b_ref
    for coefficient, quantity, length in [
        ("CL", -aero["F_w"][2], 1),
        ("CY", aero["F_w"][1], 1),
        ("CD", -aero["F_w"][0], 1),
        ("Cl", aero["M_b"][0], b),
        ("Cm", aero["M_b"][1], c),
        ("Cn", aero["M_b"][2], b),
    ]:
        assert aero[coefficient] * qS * length == pytest.approx(quantity), coefficient

    ### Nothing changes if the airplane and its reference point move together
    offset = np.array([-3, 0, 7])
    moved_airplane = asb.Airplane(
        wings=[wing.translate(offset) for wing in airplane.wings],
        fuselages=[fuselage.translate(offset) for fuselage in airplane.fuselages],
        xyz_ref=airplane.xyz_ref + offset,
    )
    moved = asb.AeroBuildup(moved_airplane, op_point).run()
    for key in ("F_g", "M_g"):
        assert np.array(moved[key]) == pytest.approx(np.array(aero[key])), key

    ### The moments about two points differ by the cross product of their distance with the force
    shift = np.array([1, 0.5, 2])
    shifted = asb.AeroBuildup(
        airplane, op_point, xyz_ref=airplane.xyz_ref + shift
    ).run()
    assert np.array(shifted["F_g"]) == pytest.approx(np.array(aero["F_g"]))
    assert np.array(shifted["M_g"]) == pytest.approx(
        np.array(aero["M_g"]) - np.cross(shift, np.array(aero["F_g"]))
    )


def test_mirrored_airplane():
    """The mirror image of an airplane in the mirrored flow has mirrored results, also near Mach 1 and with rates."""

    def run(side):
        return asb.AeroBuildup(
            make_whole_airplane(mirrored=side == -1),
            asb.OperatingPoint(
                velocity=250,
                alpha_deg=2,
                beta_deg=6 * side,
                p=2 * side,
                q=0.5,
                r=1 * side,
            ),
        ).run_with_stability_derivatives()

    aero, mirrored = run(1), run(-1)
    for coefficient in ("CL", "CD", "Cm", "CY", "Cl", "Cn"):
        for variable in ("", "a", "q", "b", "p", "r"):
            key = coefficient + variable
            changes_sign = (coefficient in ("CY", "Cl", "Cn")) != (variable in list("bpr"))  # fmt: skip
            expected = -aero[key] if changes_sign else aero[key]
            # The derivatives are forward differences, with a step of 0.001 degrees
            tolerance = 1e-4 if variable else 1e-9
            assert mirrored[key] == pytest.approx(expected, abs=tolerance), key


def make_symmetric_wing(side=1, order=1, root_y=0.3, root_twist=3.0) -> asb.Wing:
    """A symmetric wing with dihedral, twist, camber and a flap, on the right (1) or the left (-1), from its root (1) or
    its tip (-1). A section's flap belongs to the cross-section where it starts."""
    rows = [([0.0, root_y, 0.05], 1.2, root_twist), ([0.15, 2.0, 0.2], 1.0, 1.0), ([0.5, 4.5, 0.6], 0.5, -2.0)]
    xsecs = [
        asb.WingXSec(
            xyz_le=np.stack([x, side * y, z]), chord=chord, twist_deg=twist, airfoil=asb.Airfoil("naca4412")
        )
        for (x, y, z), chord, twist in rows
    ]
    xsecs[1].control_surfaces = [asb.ControlSurface(hinge_point=0.75, deflection_deg=6)]
    xsecs = xsecs[::order]
    if order == -1:
        xsecs[0].control_surfaces, xsecs[1].control_surfaces = xsecs[1].control_surfaces, []
    return asb.Wing(symmetric=True, xsecs=xsecs)


@pytest.mark.parametrize(
    "Analysis", [asb.AeroBuildup, asb.VortexLatticeMethod, asb.LiftingLine, asb.NonlinearLiftingLine]
)
def test_symmetric_wing_drawn_on_either_side_from_either_end(Analysis):
    """
    A symmetric wing gives the same results drawn on the right or the left, from its root or from its tip, also in
    sideslip and roll: its root is the end nearer the plane of symmetry (`Wing._root_is_last()`), and the gap there
    counts outward. (Before, a wing drawn on the left from its root took its tip for its root, and the airplane's
    reference span was -0.52 m instead of 9.08 m: Cl was -17 times what it is.)
    """
    options = {} if Analysis is asb.AeroBuildup else {"spanwise_resolution": 3}
    if Analysis is asb.VortexLatticeMethod:
        options["chordwise_resolution"] = 3

    def run(side, order):
        analysis = Analysis(
            asb.Airplane(wings=[make_symmetric_wing(side, order)], xyz_ref=[0.25, 0, 0]),
            asb.OperatingPoint(velocity=20, alpha_deg=4, beta_deg=3, p=0.05),
            **options,
        )
        if Analysis is asb.NonlinearLiftingLine:  # Slow, and like `LiftingLine`
            return analysis.run()
        return analysis.run_with_stability_derivatives()

    right = run(1, 1)
    keys = [key for key, value in right.items() if key[0] == "C" and np.size(value) == 1]
    assert len(keys) >= 6
    for side, order in [(-1, 1), (1, -1), (-1, -1)]:
        drawn = run(side, order)
        for key in keys:
            assert drawn[key] == pytest.approx(right[key], rel=1e-9, abs=1e-12), (side, order, key)


@pytest.mark.parametrize("library", ["torch", "torch.func", "jax", "Opti"])
def test_no_fold_where_the_root_crosses_the_plane(library, request):
    """
    Cm has one slope where the root of a symmetric wing crosses the plane of symmetry: the gap there is the root's y,
    outward, and not the least |y| of the cross-sections (Peter Sharpe's rule, 2026-12-27). The derivative at the plane in
    each library equals central differences on either side. (Before, these were -0.0225 and -0.0331.)
    """
    from aerosandbox.numpy._dispatch import gradient_of

    def Cm(root_y):  # Untwisted at the root, whose quarter chord then has the y of its leading edge
        return asb.AeroBuildup(
            asb.Airplane(wings=[make_symmetric_wing(root_y=root_y, root_twist=0.0)], xyz_ref=[0.25, 0, 0]),
            asb.OperatingPoint(velocity=20, alpha_deg=4),
        ).run()["Cm"]

    step = 1e-6
    differences = [(Cm(y + step) - Cm(y - step)) / (2 * step) for y in (-1e-4, 1e-4)]
    assert differences[0] == pytest.approx(differences[1], rel=1e-3)
    if library == "torch":
        torch = pytest.importorskip("torch")
        root_y = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        (slope,) = torch.autograd.grad(Cm(root_y), root_y)
    elif library == "torch.func":
        torch = pytest.importorskip("torch")
        slope = gradient_of(Cm, torch.tensor(0.0, dtype=torch.float64))
    elif library == "jax":
        jax = pytest.importorskip("jax")
        before = jax.config.jax_enable_x64
        jax.config.update("jax_enable_x64", True)
        request.addfinalizer(lambda: jax.config.update("jax_enable_x64", before))
        slope = gradient_of(Cm, jax.numpy.asarray(0.0))
    else:
        slope = np.get_value(gradient_of(Cm, asb.Opti().variable(init_guess=0.0)))
    assert float(slope) == pytest.approx(sum(differences) / 2, rel=1e-4)


@pytest.mark.parametrize(
    "points, chords",
    [
        ([[0, 0, 0], [0.5, 2, 0], [1, 4, 0]], [1, 0.7, 0.4]),
        ([[0, 0, 0.3], [0.2, 0, 0.8], [0.4, 0, 1.3]], [1, 0.7, 0.4]),
        ([[1.6, -4, 0], [0, 0, 0], [-0.8, 4, 0]], [0.5, 1, 0.5]),
    ],
    ids=["wing on one side", "fin", "oblique wing"],
)
def test_wing_drawn_from_its_other_end(points, chords):
    """
    The mirror image of a wing with `symmetric=False` must have mirrored results, and so must the same wing drawn from
    its other end. (In 4.x, the upper side of the airfoil was up only in one order, so the mirror image had its
    cross-sections in the opposite order.) A fin on the XZ plane is its own mirror image but for its airfoil and its
    flap, which turn over. The fuselage is an end plate for the fin in both cases.
    """
    is_fin = all(y == 0 for _, y, _ in points)

    def run(side, order=1):
        airfoil = asb.Airfoil("naca2412")
        if is_fin and side == -1:
            airfoil = airfoil.scale(1, -1)  # Upside down
        xsecs = [
            asb.WingXSec(xyz_le=[x, side * y, z], chord=chord, airfoil=airfoil)
            for (x, y, z), chord in zip(points, chords)
        ]
        # A control surface belongs to the cross-section where its section starts, here the inner one
        flap = 5 * side if is_fin else 5
        xsecs[0].control_surfaces = [asb.ControlSurface(deflection_deg=flap)]
        xsecs = xsecs[::order]
        if order == -1:
            xsecs[0].control_surfaces, xsecs[1].control_surfaces = [], xsecs[2].control_surfaces
            xsecs[2].control_surfaces = []
        fuselage = asb.Fuselage(
            xsecs=[asb.FuselageXSec(xyz_c=[x, 0, 0], radius=0.3) for x in (-3, 4)]
        )
        return asb.AeroBuildup(
            asb.Airplane(
                wings=[asb.Wing(xsecs=xsecs)],
                fuselages=[fuselage],
                xyz_ref=[0, 0, 0],
            ),
            asb.OperatingPoint(velocity=50, alpha_deg=5, beta_deg=3 * side),
        ).run()

    right, left, reversed_ = run(1), run(-1), run(1, order=-1)
    for key, sign in dict(CL=1, CD=1, CY=-1, D_induced=1, Cm=1, Cl=-1, Cn=-1).items():
        assert left[key] == pytest.approx(sign * right[key], rel=1e-6, abs=1e-9), key
        assert reversed_[key] == pytest.approx(right[key], rel=1e-6, abs=1e-9), key


@pytest.mark.parametrize(
    "Analysis",
    [
        asb.AeroBuildup,
        asb.VortexLatticeMethod,
        asb.LiftingLine,
        asb.NonlinearLiftingLine,
    ],
)
def test_units(Analysis):
    """In feet, slugs and minutes, all coefficients are the same as in meters, kilograms and seconds."""

    def run(foot, slug, minute):
        """Analyze an airplane with a separate winglet. The arguments are the size of the units, in SI units."""
        airfoil = asb.Airfoil("naca2412")

        def make_wing(xyz_les, chords, **kwargs):
            return asb.Wing(
                xsecs=[
                    asb.WingXSec(
                        xyz_le=np.array(xyz_le) / foot,
                        chord=chord / foot,
                        airfoil=airfoil,
                    )
                    for xyz_le, chord in zip(xyz_les, chords)
                ],
                **kwargs,
            )

        airplane = asb.Airplane(
            wings=[
                make_wing([[0, 0, 0], [0.3, 3, 0.1]], [1, 0.6], symmetric=True),
                make_wing([[0.35, 3, 0.1], [0.6, 3.1, 0.7]], [0.5, 0.3], symmetric=True),
                make_wing([[4, 0, 0.3], [4.3, 0, 1.3]], [0.6, 0.4]),
            ],
            xyz_ref=np.array([0.3, 0, 0.1]) / foot,
            s_ref=5 / foot**2,
            c_ref=0.8 / foot,
            b_ref=6 / foot,
        )  # fmt: skip
        options = {"spanwise_resolution": 2}
        if Analysis is asb.AeroBuildup:
            options = {}
            airplane.fuselages = [
                asb.Fuselage(
                    xsecs=[
                        asb.FuselageXSec(
                            xyz_c=np.array([x, 0, 0]) / foot, radius=radius / foot
                        )
                        for x, radius in [(-1, 0), (0, 0.3), (3, 0.3), (5, 0.1)]
                    ]
                )
            ]
        elif Analysis is asb.VortexLatticeMethod:
            options |= {"chordwise_resolution": 2, "include_profile_drag": True}
        op_point = asb.OperatingPoint(
            atmosphere=asb.UniformFluid(
                density=1.2 / slug * foot**3,
                dynamic_viscosity=1.8e-5 / slug * foot * minute,
                speed_of_sound=340 / foot * minute,
                pressure=1e5 / slug * foot * minute**2,
            ),
            velocity=200 / foot * minute,
            alpha_deg=2,
            beta_deg=3,
            p=2 * minute,
            q=1 * minute,
            r=0.5 * minute,
        )
        analysis = Analysis(airplane, op_point, **options)
        if Analysis is asb.NonlinearLiftingLine:  # Slow, and like `LiftingLine`
            return analysis.run()
        return analysis.run_with_stability_derivatives()

    si, imperial = run(1, 1, 1), run(foot=0.3048, slug=14.59, minute=60)
    for coefficient in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        for variable in ("", "a", "b", "p", "q", "r") if "CLa" in si else [""]:
            key = coefficient + variable
            assert imperial[key] == pytest.approx(si[key], rel=1e-5, abs=1e-7), key


def test_neutral_points():
    """
    About the neutral point, the lift that a change of the angle of attack makes has no moment. The same holds for the
    side force in sideslip.
    """
    airplane = make_airplane_with_control_surfaces()

    def run(x):
        return asb.AeroBuildup(
            airplane, asb.OperatingPoint(velocity=20), xyz_ref=[x, 0, 0]
        ).run_with_stability_derivatives(p=False, q=False, r=False)

    aero = run(0)
    # The drag turns with the flow, too, so the slopes of the forces in body axes are larger by CD
    assert run(aero["x_np"])["Cma"] * airplane.c_ref == pytest.approx(
        aero["CD"] * aero["x_np"], rel=0.02
    )
    assert run(aero["x_np_lateral"])["Cnb"] * airplane.b_ref == pytest.approx(
        -aero["CD"] * aero["x_np_lateral"], rel=0.02
    )
    assert run(aero["x_np"] + 0.1)["Cma"] > 0


def test_infinitely_long_wing():
    """
    A wing with a very high aspect ratio has the lift, profile drag and moment of its airfoil. (The induced drag
    does not vanish, since the span efficiency falls with the aspect ratio in the models for it.)
    """
    airfoil = asb.Airfoil("naca2412")
    wing = asb.Wing(
        xsecs=[
            asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=airfoil) for y in (0, 5e11)
        ]
    )
    op_point = asb.OperatingPoint(velocity=40, alpha_deg=5)
    aero = asb.AeroBuildup(
        asb.Airplane(wings=[wing]), op_point, xyz_ref=[-1, 0, 0]
    ).run()
    expected = airfoil.get_aero_from_neuralfoil(
        alpha_deg=5, Re=op_point.reynolds(1), mach=op_point.mach(), model_size="xsmall"
    )
    CD_profile = aero["D_profile"] / op_point.dynamic_pressure() / 5e11
    assert aero["CL"] == pytest.approx(expected["CL"], rel=0.03)
    assert CD_profile == pytest.approx(expected["CD"], rel=0.02)
    assert aero["Cm"] == pytest.approx(expected["CM"] - 1.25 * expected["CL"], rel=0.03)


@pytest.mark.parametrize(
    "aspect_ratio, measured, tolerance",
    [
        (1, [0.126, 0.301, 0.485, 0.705], 0.36),
        (1.5, [0.174, 0.384, 0.623, 0.887], 0.29),
        (2, [0.197, 0.441, 0.694, 0.940], 0.18),
    ],
)
def test_measured_lift_of_delta_wings(aspect_ratio, measured, tolerance):
    """
    Compares CL at 5, 10, 15 and 20 degrees with wind tunnel tests of delta wings with sharp edges.

    From: Polhamus, "A Concept of the Vortex Lift of Sharp-Edge Delta Wings Based on a Leading-Edge-Suction Analogy", NASA
    TN D-3767, 1966, Fig. 12. AeroBuildup is lower, as it has no lift from the vortices along the leading edges: by
    8% to 16% at an aspect ratio of 2, but by 23% to 32% at 1.
    """
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[s, s * aspect_ratio / 4, 0],
                chord=1 - s,
                airfoil=asb.Airfoil("naca0010"),
            )
            for s in (0, 1)
        ],
    )
    aero = asb.AeroBuildup(
        asb.Airplane(wings=[wing]),
        asb.OperatingPoint(velocity=30, alpha_deg=np.array([5, 10, 15, 20])),
    ).run()
    assert aero["CL"] == pytest.approx(np.array(measured), rel=tolerance)


@pytest.mark.parametrize(
    "points, op_point, avl",
    [
        ([[0, 0, 0], [0, 1, 0]], dict(alpha_deg=5), (0.437, 0, 0, 0)),
        (
            [[0, 0, 0], [0, 1, 1]],
            dict(alpha_deg=5, beta_deg=5),
            (0.447, -0.193, -0.220, 0.019),
        ),
        ([[0, 1, 0], [0, 1, 1]], dict(beta_deg=5), (0, -0.250, -0.125, 0.040)),
    ],
    ids=["flat", "V", "twin fins"],
)
def test_wings_with_an_aspect_ratio_of_two(points, op_point, avl):
    """Compares CL, CY, Cl and Cn with AVL 3.40. (Reference values of 1.) It is within 9% for the forces."""
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=xyz_le, chord=1, airfoil=asb.Airfoil("naca0012"))
            for xyz_le in points
        ],
    )
    aero = asb.AeroBuildup(
        asb.Airplane(wings=[wing], s_ref=1, c_ref=1, b_ref=1),
        asb.OperatingPoint(velocity=100, **op_point),
    ).run()
    results = [aero[key] for key in ("CL", "CY", "Cl", "Cn")]
    assert results[:3] == pytest.approx(avl[:3], rel=0.1, abs=1e-6)
    assert results[3] == pytest.approx(avl[3], abs=0.011)


@pytest.mark.parametrize(
    "deflection, avl",
    [
        (dict(aileron=5), dict(CL=0, CY=-0.0037, Cl=-0.0307, Cm=0, Cn=-0.0003)),
        (dict(elevator=5), dict(CL=0.0212, CY=0, Cl=0, Cm=-0.0911, Cn=0)),
        (dict(rudder=5), dict(CL=0, CY=-0.0070, Cl=-0.0004, Cm=0, Cn=0.0036)),
    ],
    ids=["aileron", "elevator", "rudder"],
)
def test_control_surfaces(deflection, avl):
    """
    Compares what a deflection changes with AVL 3.40, at alpha = 3 deg. A positive deflection moves the trailing edge down
    (on the right side, for ailerons), or to the left for a fin. The main effects are within 16% here.
    """
    op_point = asb.OperatingPoint(velocity=60, alpha_deg=3)
    deflected, neutral = [
        asb.AeroBuildup(make_airplane_with_control_surfaces(**kwargs), op_point).run()
        for kwargs in (deflection, {})
    ]
    for key, value in avl.items():
        change = deflected[key] - neutral[key]
        assert change == pytest.approx(value, rel=0.18, abs=0.0025), key


@pytest.mark.parametrize("sweep, avl", [(0, (4.603, 5.378)), (30, (4.136, 4.660))])
def test_lift_slope_at_high_speed(sweep, avl):
    """Compares CLa at Mach 0.1 and 0.6 with AVL 3.40, for an aspect ratio of 8. It is up to 9% higher here."""
    op_point = asb.OperatingPoint(velocity=np.array([0.1, 0.6]) * 340.3)
    aero = asb.AeroBuildup(
        make_wing_airplane(sweep=sweep, airfoil="naca0008"), op_point
    ).run_with_stability_derivatives(beta=False, p=False, q=False, r=False)
    assert aero["CLa"] == pytest.approx(np.array(avl), rel=0.1)


def test_wave_drag_and_analysis_confidence():
    """Sweep delays the wave drag, and stall lowers the confidence of NeuralFoil."""

    def run(mach, alpha, sweep=0, **kwargs):
        op_point = asb.OperatingPoint(velocity=mach * 340, alpha_deg=alpha)
        return asb.AeroBuildup(
            make_wing_airplane(sweep=sweep), op_point, **kwargs
        ).run()

    straight, swept = run(0.8, 1), run(0.8, 1, sweep=30)
    assert 0.2 * straight["D"] < straight["D_wave"] < straight["D_profile"]
    assert swept["D_wave"] < 1e-3 * straight["D_wave"]
    without = run(0.8, 1, include_wave_drag=False)
    assert without["D_wave"] < 1e-6 * without["D"] < 1e-6 * straight["D"]

    low_speed, stalled = run(0.2, 4), run(0.2, 40)
    assert low_speed["D_wave"] < 1e-6 * low_speed["D"]
    assert stalled["analysis_confidence"] < 0.9 < low_speed["analysis_confidence"] <= 1
    # The wing's and the airplane's confidence is a smooth minimum of the strips': never above it, at most 0.01 below
    [wing] = stalled["wing_aero_components"]
    assert len(wing.sectional_analysis_confidences) == len(wing.sectional_loads)
    lowest = min(wing.sectional_analysis_confidences)
    for value in (wing.analysis_confidence, stalled["analysis_confidence"]):
        assert lowest - 0.01 <= value <= lowest

    # In a roll, the lowest strip changes from one side to the other at p = 0, where the slope has no kink
    def run_rolling(p):
        op_point = asb.OperatingPoint(velocity=20, alpha_deg=10, p=p)
        return asb.AeroBuildup(make_wing_airplane(), op_point).run()

    p = cas.MX.sym("p")
    confidence = to_casadi(run_rolling(from_casadi(p, 0.0))["analysis_confidence"])
    function = cas.Function("f", [p], [confidence, cas.jacobian(confidence, p)])
    rates = np.array([-0.3, -1e-3, -1e-9, 1e-9, 1e-3, 0.3])
    values, slopes = [np.array(x).ravel() for x in function(rates[None, :])]
    aero = run_rolling(rates)
    [wing] = aero["wing_aero_components"]
    lowest = np.min(np.array(wing.sectional_analysis_confidences), axis=0)
    assert np.all((lowest - 0.01 <= values) & (values <= lowest + 1e-12))
    assert values == pytest.approx(aero["analysis_confidence"], rel=1e-12)
    assert slopes[0] > 0 > slopes[-1]  # The side that is lowest changes
    assert slopes[2:4] == pytest.approx([0, 0], abs=1e-6 * slopes[0])
    step = 1e-6  # The exact slopes are those of central differences, also next to the switch
    for rate, slope in zip(rates[[0, 1, 4, 5]], slopes[[0, 1, 4, 5]]):
        ahead, behind = [
            run_rolling(rate + s)["analysis_confidence"] for s in (step, -step)
        ]
        assert slope == pytest.approx((ahead - behind) / (2 * step), rel=1e-4, abs=1e-8)


def test_smooth_maximum_has_no_kink():
    """The smooth maximum of spans has the same slope on both sides of where another element becomes the largest."""
    from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.softmax_scalefree import (
        softmax_scalefree,
    )

    def tie(t):  # The two largest elements are equal at t = 0
        return softmax_scalefree(np.array([1 + t, 1 - t, 0.3]))

    step = 1e-7
    left, right = [(tie(s) - tie(0)) / s for s in (-step, step)]
    assert left == pytest.approx(right, abs=1e-4)  # A softness of 1% of the largest one gave -0.0069 and 0.0069
    assert 1 < tie(0) < 1.01


def test_second_derivative_in_sweep_of_an_unswept_wing():
    """IPOPT's exact Hessian at an unswept wing, a usual first guess: an absolute value of the sweep set it to zero."""

    def get_CL(sweep):
        op_point = asb.OperatingPoint(velocity=30, alpha_deg=4)
        return asb.AeroBuildup(make_wing_airplane(sweep=sweep), op_point).run()["CL"]

    x = cas.MX.sym("x")
    CL = to_casadi(get_CL(from_casadi(x, 0.0)))
    hessian = float(cas.Function("h", [x], [cas.hessian(CL, x)[0]])(0.0))
    step = 1e-3
    difference = (get_CL(step) - 2 * get_CL(0.0) + get_CL(-step)) / step**2
    assert hessian == pytest.approx(difference, rel=1e-3)


def test_results_have_the_shape_of_the_operating_point():
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=asb.Airfoil("naca4412"))
            for y in (0, 5)
        ],
    )
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[-2, 0, 0], radius=0),
            asb.FuselageXSec(xyz_c=[4, 0, 0], radius=0.5),
        ]
    )
    airplane = asb.Airplane(wings=[wing], fuselages=[fuselage])

    for alpha in (5, np.array([5.0]), np.linspace(0, 5, 3)):
        aero = asb.AeroBuildup(
            airplane=airplane, op_point=asb.OperatingPoint(velocity=20, alpha_deg=alpha)
        ).run_with_stability_derivatives()

        for key in ("L", "CL", "CD", "Cm", "CLa", "x_np"):
            assert np.shape(aero[key]) == np.shape(alpha)
        assert np.shape(aero["F_g"]) == np.shape(alpha) + (3,)  # The last axis is xyz


@pytest.mark.parametrize("AnalysisClass", [asb.AeroBuildup, asb.VortexLatticeMethod])
@pytest.mark.parametrize("name", ["velocity", "alpha_deg"])
def test_one_nan_does_not_change_the_other_points(AnalysisClass, name):
    """
    Flight data often have gaps. A speed of NaN used to turn off the transonic model for all points, which halved the drag
    of this wing at Mach 0.8.
    """
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, y, 0], chord=1, airfoil=asb.Airfoil("rae2822")
                    )
                    for y in (0, 4)
                ],
            )
        ]
    )
    state = {"velocity": np.array([100.0, 270.0]), "alpha_deg": np.array([2.0, 2.0])}

    def get_results():
        aero = AnalysisClass(airplane, asb.OperatingPoint(**state)).run()
        return np.array([aero["CL"], aero["CD"], aero["Cm"]])

    expected = get_results()
    state[name] = np.array([np.nan, state[name][1]])
    results = get_results()
    assert results[:, 1] == pytest.approx(expected[:, 1], rel=1e-10)
    assert np.all(np.isnan(results[:, 0]))


def test_stability_derivatives_of_array_operating_points():
    """
    The derivatives of an array of operating points must equal those of one point at a time, and the analysis must not
    change the arrays that the user passed.
    """
    airplane = make_whole_airplane()
    alpha = np.array([0, 3, 6])  # Integers, on purpose
    beta = np.array([0.0, 2.0, -1.0])

    def derivatives(alpha, beta):
        return asb.AeroBuildup(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=20, alpha_deg=alpha, beta_deg=beta),
        ).run_with_stability_derivatives()

    together = derivatives(alpha, beta)
    one_by_one = [derivatives(a, b) for a, b in zip([0, 3, 6], [0.0, 2.0, -1.0])]

    for key in ("CLa", "Cma", "Cnb", "CLb", "Clp", "Cmq", "Cnr", "x_np_lateral"):
        assert together[key] == pytest.approx(
            np.array([float(aero[key]) for aero in one_by_one]), rel=1e-6, abs=1e-6
        )

    assert list(alpha) == [0, 3, 6]
    assert list(beta) == [0.0, 2.0, -1.0]


@pytest.mark.parametrize("library", ["numbers", "Opti", "torch", "torch.vmap", "jax"])
def test_exact_stability_derivatives(library, request):
    """
    The stability derivatives are exact, by automatic differentiation in the library of the inputs: they equal central
    differences of `run()`, within the error of these.
    """
    airplane = make_whole_airplane()
    state = dict(velocity=20.0, alpha_deg=4.0, beta_deg=3.0, p=0.1, q=0.2, r=-0.1)
    radians = dict(alpha_deg=np.degrees(1), beta_deg=np.degrees(1))
    radians |= dict(p=40 / airplane.b_ref, q=40 / airplane.c_ref, r=40 / airplane.b_ref)

    def analyze(**changes):
        return asb.AeroBuildup(airplane, asb.OperatingPoint(**{**state, **changes}))

    if library == "numbers":
        aero = analyze().run_with_stability_derivatives()
    elif library == "Opti":
        alpha = asb.Opti().variable(init_guess=state["alpha_deg"])
        aero = analyze(alpha_deg=alpha).run_with_stability_derivatives()
        aero = {
            key: np.get_value(value) for key, value in aero.items() if key[0] == "C"
        }
    elif library == "jax":
        jax = request.getfixturevalue("jax_with_double_precision")
        aero = analyze(alpha_deg=jax.numpy.array(4.0)).run_with_stability_derivatives()
    else:
        torch = pytest.importorskip("torch")
        alpha = torch.tensor([state["alpha_deg"], 2.0], dtype=torch.float64)
        if library == "torch":
            aero = analyze(alpha_deg=alpha[0]).run_with_stability_derivatives()
        else:
            keys = [
                c + v for c in ("CL", "CD", "CY", "Cl", "Cm", "Cn") for v in "abpqr"
            ]

            def get_derivatives(alpha):
                aero = analyze(alpha_deg=alpha).run_with_stability_derivatives()
                return torch.stack([torch.as_tensor(aero[key]) for key in keys])

            aero = dict(zip(keys, torch.vmap(get_derivatives)(alpha)[0]))

    step = 1e-6  # The rates change the drag much in a step of 1e-4
    for name, radian in radians.items():
        ahead, behind = [
            analyze(**{name: state[name] + sign * step * radian}).run()
            for sign in (1, -1)
        ]
        for coefficient in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
            difference = (ahead[coefficient] - behind[coefficient]) / (2 * step)
            assert float(aero[coefficient + name[0]]) == pytest.approx(
                difference, rel=1e-5, abs=1e-7
            ), coefficient + name[0]


def test_optimization_with_a_limit_on_the_neutral_point(monkeypatch):
    """
    A limit on the neutral point, with IPOPT's exact Hessian: the exact derivatives give the optimum of central
    differences, and NeuralFoil's block gives the third derivatives that this needs, not NeuralFoil's own graph.
    """
    from aerosandbox.geometry.airfoil._neuralfoil_block import _NeuralFoil

    def refuse(*args):
        raise AssertionError("NeuralFoil's graph")

    monkeypatch.setattr(_NeuralFoil, "formulas", refuse)
    runs = []
    for name in ("jets", "tensors"):  # Whichever takes less time, see `_block._uses_jets()`
        method = getattr(_NeuralFoil, name)
        monkeypatch.setattr(_NeuralFoil, name, lambda *a, method=method: runs.append(1) or method(*a))

    def solve(exact: bool):
        opti = asb.Opti()
        alpha = opti.variable(init_guess=3.0)
        tail_chord = opti.variable(init_guess=0.3, lower_bound=0.05)
        airplane = make_wing_airplane(airfoil="naca2412")
        tail = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(
                    xyz_le=[3, y, 0], chord=tail_chord, airfoil=asb.Airfoil("naca0010")
                )
                for y in (0, 1)
            ],
        )
        airplane.parts.append(tail)

        def run(alpha):
            op_point = asb.OperatingPoint(velocity=20, alpha_deg=alpha)
            return asb.AeroBuildup(airplane, op_point)

        if exact:
            aero = run(alpha).run_with_stability_derivatives(
                beta=False, p=False, q=False, r=False
            )
            x_np = aero["x_np"]
        else:
            aero = run(alpha).run()
            step = 1e-4
            ahead, behind = [
                run(alpha + sign * np.degrees(step)).run() for sign in (1, -1)
            ]
            CLa, Cma = [(ahead[key] - behind[key]) / (2 * step) for key in ("CL", "Cm")]
            x_np = -Cma / CLa * airplane.c_ref
        opti.subject_to([aero["CL"] == 0.5, x_np >= 0.6])
        opti.minimize(aero["CD"] + 0.01 * tail_chord)
        sol = opti.solve(verbose=False)
        if exact:  # Also after the solve, and without parameters of the user's
            later = run(alpha).run_with_stability_derivatives(
                beta=False, p=False, q=False, r=False
            )
            assert sol(later["x_np"]) == pytest.approx(sol(x_np), rel=1e-12)
            assert sol.sensitivity_report()["parameters"] == []
        return sol(alpha), sol(tail_chord), sol(x_np)

    exact = solve(exact=True)
    assert runs  # The third derivatives
    differences = solve(exact=False)
    assert exact[2] == pytest.approx(0.6, abs=1e-8)  # The limit holds
    assert exact == pytest.approx(differences, rel=1e-5)


def make_wing_airplane(
    aspect_ratio=8, taper=1, sweep=0, dihedral=0, airfoil="naca0012", flap=0
):
    """Make an airplane that is a trapezoidal wing with a root chord of 1 m, about the root's quarter-chord point."""
    half_span = aspect_ratio * (1 + taper) / 4
    return asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[
                            y * np.tand(sweep) - 0.25 * chord,
                            y,
                            y * np.tand(dihedral),
                        ],
                        chord=chord,
                        airfoil=asb.Airfoil(airfoil),
                        control_surfaces=[
                            asb.ControlSurface(hinge_point=0.75, deflection_deg=flap)
                        ],
                    )
                    for y, chord in [(0, 1), (half_span, taper)]
                ],
            )
        ],
        xyz_ref=[0, 0, 0],
    )


@pytest.mark.parametrize(
    "aspect_ratio, taper, sweep, avl",
    [
        (6, 1, 0, 0.05306),
        (10, 0.6, 20, 0.03237),
        (16, 0.3, 35, 0.01998),
        (8, 2, 0, 0.0435),
    ],
)
def test_induced_drag_of_a_wing(aspect_ratio, taper, sweep, avl):
    """
    Compares CDi / CL^2 with the Trefftz-plane result of AVL 3.40, at alpha = 5 deg. (40 spanwise by 8 chordwise
    panels, uniformly spaced.) It is within 5% here.
    """
    airplane = make_wing_airplane(aspect_ratio, taper, sweep)
    op_point = asb.OperatingPoint(velocity=30, alpha_deg=5)
    aero = asb.AeroBuildup(airplane, op_point).run()

    CDi = aero["D_induced"] / op_point.dynamic_pressure() / airplane.s_ref
    assert CDi / aero["CL"] ** 2 == pytest.approx(avl, rel=0.06)


def test_optimal_taper():
    """
    Finds the chords with the least drag at the same lift, span and area, from equal chords. Hoerner gives a taper ratio
    of 0.45 for the least induced drag. The model for the span efficiency must not lead to a wing with a wider tip.
    """
    opti = asb.Opti()
    root_chord = opti.variable(init_guess=1, lower_bound=0.1)
    tip_chord = opti.variable(init_guess=1, lower_bound=0.1)
    alpha = opti.variable(init_guess=5)
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[-chord / 4, y, 0],
                        chord=chord,
                        airfoil=asb.Airfoil("naca2412"),
                    )
                    for y, chord in [(0, root_chord), (4, tip_chord)]
                ],
            )
        ],
        s_ref=8,
    )
    aero = asb.AeroBuildup(
        airplane, asb.OperatingPoint(velocity=40, alpha_deg=alpha)
    ).run()
    opti.subject_to([(root_chord + tip_chord) / 2 == 1, aero["CL"] == 0.7])
    opti.minimize(aero["D"])
    sol = opti.solve(verbose=False)

    assert 0.35 < sol(tip_chord / root_chord) < 0.6


@pytest.mark.parametrize(
    "wing, avl",
    [
        (dict(aspect_ratio=8, airfoil="naca4412"), 0.357),
        (dict(aspect_ratio=4, airfoil="naca4412"), 0.291),
        (dict(aspect_ratio=8, flap=5), 0.249),
        (dict(aspect_ratio=4, flap=5), 0.202),
    ],
)
def test_lift_of_camber_and_flaps(wing, avl):
    """
    Compares CL at alpha = 0 with AVL 3.40, for wings with camber or a full-span flap. (32 spanwise by 16 chordwise
    panels, uniformly spaced.) It is within 7% here.
    """
    aero = asb.AeroBuildup(
        make_wing_airplane(**wing), asb.OperatingPoint(velocity=50, alpha_deg=0)
    ).run()
    assert aero["CL"] == pytest.approx(avl, rel=0.1)


@pytest.mark.parametrize("sweep, avl", [(15, -0.0193), (30, -0.0377), (45, -0.0545)])
def test_roll_due_to_sideslip_from_sweep(sweep, avl):
    """
    Compares the part of Clb (in body axes) that sweep adds with AVL 3.40, for wings with an aspect ratio of 8 at
    alpha = 4 deg. (32 spanwise by 8 chordwise panels, uniformly spaced.) It is 22% to 24% too strong here, since
    AeroBuildup spreads the lift evenly to the wingtips. AVL's Clb of the wing without sweep, which AeroBuildup leaves
    out, is -0.031.
    """
    Clb, Clb_unswept = [
        asb.AeroBuildup(
            make_wing_airplane(sweep=s), asb.OperatingPoint(velocity=50, alpha_deg=4)
        ).run_with_stability_derivatives(alpha=False, p=False, q=False, r=False)["Clb"]
        for s in (sweep, 0)
    ]
    assert Clb - Clb_unswept == pytest.approx(avl, rel=0.25)


@pytest.mark.parametrize("gap, avl", [(1, 0.0625), (4, 0.0486)])
def test_induced_drag_of_a_biplane(gap, avl):
    """
    Compares CDi / CL^2 with the Trefftz-plane result of AVL 3.40, for two wings with an aspect ratio of 8 and a chord
    of 1 m, one above the other. (32 spanwise by 6 chordwise panels each, uniformly spaced.) It is within 5% here.
    """
    wing = make_wing_airplane().wings[0]
    biplane = asb.Airplane(wings=[wing, wing.translate([0, 0, gap])], s_ref=16)
    op_point = asb.OperatingPoint(velocity=30, alpha_deg=5)
    aero = asb.AeroBuildup(biplane, op_point).run()

    CDi = aero["D_induced"] / op_point.dynamic_pressure() / biplane.s_ref
    assert CDi / aero["CL"] ** 2 == pytest.approx(avl, rel=0.06)


def make_wing_in_pieces(points, chords, cuts, incidence=0):
    """
    Make a symmetric wing from its cross-sections, divided into several wings at some of these.

    Parameters
    ----------
    points, chords : list
        The leading edge and the chord of each cross-section.
    cuts : list[int]
        The cross-sections where one wing ends and the next one starts.
    """
    xsecs = [
        asb.WingXSec(
            xyz_le=point,
            chord=chord,
            twist_deg=incidence,
            airfoil=asb.Airfoil("naca2412"),
        )
        for point, chord in zip(points, chords)
    ]
    ends = [0, *cuts, len(xsecs) - 1]
    return asb.Airplane(
        wings=[
            asb.Wing(symmetric=True, xsecs=xsecs[i : j + 1])
            for i, j in zip(ends[:-1], ends[1:])
        ],
        s_ref=8,
        c_ref=1,
        b_ref=8,
        xyz_ref=[0, 0, 0],
    )


@pytest.mark.parametrize(
    "points, chords, drag_tolerance",
    [
        ([[0, 0, 0], [0, 2, 0], [0, 4, 0]], [1, 0.8, 0.6], 0.15),
        ([[0, 0, 0], [0, 2, 0], [0.1, 4, 0.3]], [1, 1, 1], 0.15),
        ([[0, 0, 0], [0.4, 2, 0], [0.8, 4, 0]], [1, 1, 1], 0.15),
        ([[0, 0, 0], [0.2, 1.5, 0], [0.4, 3, 0.1], [0.6, 4, 0.3]], [1, 0.9, 0.7, 0.4], 0.15),
        ([[0, 0, 0], [0.1, 4, 0.2], [0.3, 4.8, 0.25]], [1, 0.6, 0.3], 0.5),
    ],
    ids=["tapered", "center section and panels", "swept", "three pieces", "tip extension"],
)  # fmt: skip
def test_wing_in_pieces(points, chords, drag_tolerance):
    """
    A wing that is drawn as several wings, side by side, must have about the same results as the whole wing. A short
    piece at the tip gets too much lift here, and with it too much induced drag.
    """
    op_point = asb.OperatingPoint(velocity=30, alpha_deg=2)
    whole, pieces = [
        asb.AeroBuildup(
            make_wing_in_pieces(points, chords, cuts, incidence=3), op_point
        ).run()
        for cuts in ([], range(1, len(points) - 1))
    ]
    assert pieces["CL"] == pytest.approx(whole["CL"], rel=0.06)
    assert pieces["D_induced"] == pytest.approx(whole["D_induced"], rel=drag_tolerance)
    assert pieces["Cm"] == pytest.approx(whole["Cm"], abs=0.03)


def test_canted_fins_on_a_wing():
    """
    The bound vortices of the fins start close to that of the wing, but hardly change its lift: `LiftingLine` gives a
    change of CL by -0.001.
    """
    airplane = make_wing_in_pieces([[0, 0, 0], [0.4, 4, 0]], [1, 0.6], cuts=[])
    fins = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=point, chord=chord, airfoil=asb.Airfoil("naca0010"))
            for point, chord in [([0.2, 1, 0], 0.4), ([0.4, 1.46, 0.39], 0.3)]
        ],
    )
    with_fins = airplane.copy()
    with_fins.wings = [*airplane.wings, fins]
    CL, CL_with_fins = [
        asb.AeroBuildup(x, asb.OperatingPoint(velocity=30, alpha_deg=5)).run()["CL"]
        for x in (airplane, with_fins)
    ]
    assert CL_with_fins == pytest.approx(CL, abs=0.03)


def test_wing_in_pieces_with_variables():
    """This includes the gap at the root of the inner wing, which has no width."""

    def run(y_cut, tip_chord, sweep):
        airplane = make_wing_in_pieces(
            [[0, 0, 0], [0, y_cut, 0], [sweep, 4, 0]], [1, 1, tip_chord], cuts=[1]
        )
        aero = asb.AeroBuildup(
            airplane, asb.OperatingPoint(velocity=30, alpha_deg=5)
        ).run()
        return [aero[key] for key in ("CL", "CD", "Cm")]

    x = cas.MX.sym("x", 3)
    y = cas.vertcat(*run(*cas.vertsplit(x)))
    function = cas.Function("run", [x], [y, cas.jacobian(y, x)])

    x0 = np.array([2, 0.7, 0.1])
    value, jacobian = [output.full() for output in function(x0)]
    assert value[:, 0] == pytest.approx(np.array(run(*x0)), rel=1e-9)
    for i, step in enumerate(1e-4 * np.eye(3)):
        finite_difference = np.array(run(*(x0 + step))) - np.array(run(*(x0 - step)))
        assert jacobian[:, i] == pytest.approx(finite_difference / 2e-4, abs=1e-5)


def make_wing_and_tail(x_tail, z_tail, scale=1):
    """Make a wing with an aspect ratio of 8 and a chord of 1 m, and a tail (or a canard, if x_tail is negative)."""

    def make_wing(x, z, half_span, chord):
        return asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(
                    xyz_le=[x - 0.25 * chord, y, z],
                    chord=chord,
                    airfoil=asb.Airfoil("naca0012"),
                )
                for y in (0, half_span * scale)
            ],
        )

    return asb.Airplane(
        wings=[make_wing(0, 0, 4, 1), make_wing(x_tail, z_tail, 1.5, 0.6)],
        s_ref=8,
        c_ref=1,
        b_ref=8,
        xyz_ref=[0, 0, 0],
    )


@pytest.mark.parametrize(
    "x_tail, z_tail, avl",
    [
        (4, 0, 0.464),
        (4, 0.5, 0.477),
        (4, 1.5, 0.523),
        (-3, 0, -0.556),
        (-3, 0.3, -0.551),
    ],
)
def test_neutral_point_with_a_tail_or_a_canard(x_tail, z_tail, avl):
    """
    Compares x_np with AVL 3.40, at alpha = 3 deg. (32 or 24 spanwise by 8 chordwise panels, uniformly spaced.)
    AeroBuildup is within 0.04 chords. Without the flow that the wings induce on each other, it is off by 0.16 with the
    first tail.
    """
    aero = asb.AeroBuildup(
        make_wing_and_tail(x_tail, z_tail), asb.OperatingPoint(velocity=50, alpha_deg=3)
    ).run_with_stability_derivatives(beta=False, p=False, q=False, r=False)
    assert aero["x_np"] == pytest.approx(avl, abs=0.04)


def test_wing_with_a_step_and_a_tail():
    """
    A step in the chord of a wing (two cross-sections at the same place) must change the flow at the tail as a very
    short transition does. A step of zero size changes nothing.
    """

    def run(chord_outside, step_width):
        airplane = make_wing_and_tail(4, 0.5)
        root, tip = airplane.parts[0].xsecs
        inside, outside = root.copy(), root.copy()
        inside.xyz_le = root.xyz_le + np.array([0, 1, 0])
        outside.xyz_le = inside.xyz_le + np.array([0, step_width, 0])
        outside.chord = tip.chord = chord_outside
        airplane.parts[0].xsecs = [root, inside, outside, tip]
        aero = asb.AeroBuildup(
            airplane, asb.OperatingPoint(velocity=50, alpha_deg=3)
        ).run()
        return [aero[key] for key in ("CL", "CD", "Cm")]

    assert run(0.5, step_width=0) == pytest.approx(run(0.5, step_width=1e-4), rel=5e-3)

    without_step = make_wing_and_tail(4, 0.5)
    middle = without_step.parts[0].xsecs[0].copy()
    middle.xyz_le = middle.xyz_le + np.array([0, 1, 0])
    without_step.parts[0].xsecs.insert(1, middle)
    aero = asb.AeroBuildup(
        without_step, asb.OperatingPoint(velocity=50, alpha_deg=3)
    ).run()
    assert run(1, step_width=0) == pytest.approx(
        [aero[key] for key in ("CL", "CD", "Cm")], rel=1e-10
    )


def test_wings_on_each_other_are_one_block():
    """In an optimization, the cores of the vortices of the wings on each other are one block for all pairs of wings,
    which costs as much to call as one for each pair, and none for points held outside all cores, as here; the lift is
    that of numbers."""

    def run(scale):
        airplane = make_wing_and_tail(4, 0.5, scale=scale)
        return asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=50, alpha_deg=3)).run()

    opti = asb.Opti()
    scale = opti.variable(init_guess=1.1)
    aero = run(scale)
    expression = opti.casadi(aero["CL"])
    f = cas.Function("f", cas.symvar(expression), [expression])
    calls = [f.instruction_MX(k).which_function().name() for k in range(f.n_instructions()) if f.instruction_id(k) == cas.OP_CALL]
    assert calls.count("solid_core_factor") == 0
    opti.subject_to(scale == 1)
    sol = opti.solve(verbose=False)
    assert sol(aero["CL"]) == pytest.approx(run(1.0)["CL"], rel=1e-12)


def test_gradients_of_an_airplane_with_two_wings():
    """The gradients with respect to the operating point and the geometry must equal finite differences."""

    def run(x):
        aero = asb.AeroBuildup(
            make_wing_and_tail(4, 0.5, scale=x[1]),
            asb.OperatingPoint(velocity=50, alpha_deg=x[0], beta_deg=2),
        ).run()
        return [aero[key] for key in ("L", "D", "m_b", "n_b")]

    x = cas.MX.sym("x", 2)
    y = cas.vertcat(*run(x))
    function = cas.Function("run", [x], [y, cas.jacobian(y, x)])

    x0 = np.array([3.0, 1.1])
    value, jacobian = [output.full() for output in function(x0)]
    assert value[:, 0] == pytest.approx(np.array(run(x0)), rel=1e-6, abs=1e-6)

    for i, step in enumerate(1e-4 * np.eye(2)):
        finite_difference = np.array(run(x0 + step)) - np.array(run(x0 - step))
        assert jacobian[:, i] == pytest.approx(
            finite_difference / 2e-4, rel=1e-4, abs=1e-3
        )


def test_only_the_position_along_x_is_a_variable():
    """The sweep and the position of the tail are variables here, and the span is not."""

    def run(tip_x, tail_x):
        airplane = make_wing_and_tail(tail_x, 0.5)
        airplane.parts[0].xsecs[-1].xyz_le = np.array([tip_x, 4, 0])
        aero = asb.AeroBuildup(
            airplane, asb.OperatingPoint(velocity=50, alpha_deg=3)
        ).run()
        return [aero[key] for key in ("CL", "CD", "Cm")]

    x = cas.MX.sym("x", 2)
    values = cas.Function("run", [x], [cas.vertcat(*run(x[0], x[1]))])([0.8, 4])
    assert values.full()[:, 0] == pytest.approx(run(0.8, 4), rel=1e-9)


def test_trim_in_optimization():
    """Trims an airplane with a tail, by its angle of attack and its elevator."""
    opti = asb.Opti()
    alpha = opti.variable(init_guess=0)
    elevator = opti.variable(init_guess=0)

    airplane = make_wing_and_tail(4, 0.5)
    airplane.parts[1].xsecs[0].control_surfaces = [
        asb.ControlSurface(name="elevator", deflection_deg=elevator, hinge_point=0.7)
    ]
    aero = asb.AeroBuildup(
        airplane, asb.OperatingPoint(velocity=50, alpha_deg=alpha), xyz_ref=[0.2, 0, 0]
    ).run()
    opti.subject_to([aero["CL"] == 0.5, aero["Cm"] == 0])
    sol = opti.solve(verbose=False)

    assert 4 < sol(alpha) < 6
    assert -5 < sol(elevator) < 0


def test_derivative_along_one_direction_is_differentiated_alone():
    """
    With all five derivatives asked for, a constraint on Cnb alone has in its graph the airfoil analyses' derivatives
    along beta only: its Jacobian and Hessian then don't differentiate those along alpha, p, q and r.
    """
    opti = asb.Opti()
    x_tail = opti.variable(init_guess=4, lower_bound=1, upper_bound=10)
    alpha = opti.variable(init_guess=3)
    aero = asb.AeroBuildup(
        make_wing_and_tail(x_tail, 0.5),
        asb.OperatingPoint(velocity=50, alpha_deg=alpha),
        xyz_ref=[0.25, 0, 0],
    ).run_with_stability_derivatives()
    Cnb = to_casadi(aero["Cnb"])
    f = cas.Function("f", cas.symvar(Cnb), [Cnb])
    assert {g.name() for g in f.find_functions() if "neuralfoil" in g.name()} <= {
        "neuralfoil",
        "fwd1_neuralfoil",
    }


def test_derivatives_along_all_directions_are_differentiated_together():
    """With constraints on derivatives along all five directions, the airfoil analyses' derivatives are one sweep."""
    from aerosandbox.optimization._casadi_engine import _get_columns

    opti = asb.Opti()
    x_tail = opti.variable(init_guess=4, lower_bound=1, upper_bound=10)
    alpha = opti.variable(init_guess=3)
    aero = asb.AeroBuildup(
        make_wing_and_tail(x_tail, 0.5),
        asb.OperatingPoint(velocity=50, alpha_deg=alpha),
        xyz_ref=[0.25, 0, 0],
    ).run_with_stability_derivatives()
    columns = cas.vertcat(*_get_columns([aero[k] for k in ("Cma", "Cnb", "Clp", "Cmq", "Cnr")]))
    f = cas.Function("f", cas.symvar(columns), [columns])
    assert {g.name() for g in f.find_functions() if "neuralfoil" in g.name()} == {
        "neuralfoil",
        "fwd5_neuralfoil",
    }


def make_vee(
    aspect_ratio, dihedral, airfoil="naca0010", taper=1, sweep=0, n_sections=1
):
    """
    Make an airplane that is a wing of two straight halves that meet at an angle. Each has a length of 1 m.

    The aspect ratio and the reference area are measured along the surface.
    """
    root_chord = 4 / aspect_ratio / (1 + taper)
    return asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[
                            s * np.tand(sweep) + 0.25 * root_chord * (1 - taper) * s,
                            s * np.cosd(dihedral),
                            s * np.sind(dihedral),
                        ],
                        chord=root_chord * (1 + (taper - 1) * s),
                        airfoil=asb.Airfoil(airfoil),
                    )
                    for s in np.linspace(0, 1, n_sections + 1)
                ],
            )
        ],
        xyz_ref=[0, 0, 0],
        s_ref=4 / aspect_ratio,
        c_ref=2 / aspect_ratio,
        b_ref=2,
    )


@pytest.mark.parametrize(
    "wing, avl",
    [
        (dict(aspect_ratio=3, dihedral=60), (1.066, -1.167, -0.357)),
        (dict(aspect_ratio=6, dihedral=35), (3.003, -0.913, -0.415)),
        (dict(aspect_ratio=12, dihedral=5), (5.049, -0.0300, -0.0888)),
        (
            dict(aspect_ratio=4, dihedral=35, taper=0.5, sweep=25),
            (2.595, -0.675, -0.308),
        ),
    ],
)
def test_wing_with_dihedral(wing, avl):
    """
    Compares CLa, CYb and Clb with AVL 3.40, at alpha = 0. It is within 15% here. With one effective aspect ratio for
    all loads, CYb and Clb were 28% to 70% too strong, and CLa at 60 degrees of dihedral was 39% too low.
    """
    aero = asb.AeroBuildup(
        make_vee(**wing), asb.OperatingPoint(velocity=60)
    ).run_with_stability_derivatives(p=False, q=False, r=False)
    assert [aero[key] for key in ("CLa", "CYb", "Clb")] == pytest.approx(avl, rel=0.16)


@pytest.mark.parametrize(
    "airfoil, wing, measured",
    [
        ("clarky", dict(aspect_ratio=6), 0.000215),
        ("naca23012", dict(aspect_ratio=6.383), 0.00021),
        ("naca23012", dict(aspect_ratio=6.097, taper=1 / 3, sweep=14), 0.00021),
    ],
)
def test_measured_roll_due_to_dihedral(airfoil, wing, measured):
    """
    Compares the change of Clb due to 5 degrees of dihedral with wind tunnel tests. The measured values are per degree of
    sideslip and of dihedral.

    From: Shortal, "Effect of Tip Shape and Dihedral on Lateral-Stability Characteristics", NACA Report 548, 1935; and
    Bamber and House, "Wind-Tunnel Investigation of Effect of Yaw on Lateral-Stability Characteristics. I - Four N.A.C.A.
    23012 Wings of Various Plan Forms with and without Dihedral", NACA TN 703, 1939. It is 6% too low to 17% too high here
    (the wings in the tests had rounded tips), and was 40% to 74% too high.
    """
    Clb, Clb_flat = [
        asb.AeroBuildup(
            make_vee(dihedral=dihedral, airfoil=airfoil, n_sections=2, **wing),
            asb.OperatingPoint(velocity=36, alpha_deg=2),
        ).run_with_stability_derivatives(alpha=False, p=False, q=False, r=False)["Clb"]
        for dihedral in (5, 0)
    ]
    assert Clb - Clb_flat == pytest.approx(-measured * 5 * 180 / np.pi, rel=0.22)


def test_measured_vee_tail():
    """
    Compares the side force of an isolated V-tail with wind tunnel tests, relative to the lift of the same tail without
    dihedral. (NeuralFoil's lift slope is much higher than the measured one at this Reynolds number, 200,000.)

    From: Purser and Campbell, "Experimental Verification of a Simplified Vee-Tail Theory and Analysis of Available Data on
    Complete Models with Vee Tails", NACA Report 823, 1945, Fig. 5. It is 20% too high here, and was 70% too high.
    """

    def run(dihedral, **kwargs):
        return asb.AeroBuildup(
            make_vee(
                aspect_ratio=5.55, taper=0.39, dihedral=dihedral, airfoil="naca0012"
            ),
            asb.OperatingPoint(velocity=8, **kwargs),
        ).run()

    ratio = run(38.8, beta_deg=4)["CY"] / run(0, alpha_deg=4)["CL"]
    assert ratio == pytest.approx(-0.0149 / 0.0675, rel=0.25)


def test_vee_tail_behind_a_wing():
    """
    Compares the static margin and the directional stability with AVL 3.40, for a wing with a V-tail at 35 degrees of
    dihedral. With one effective aspect ratio for all loads, they were 0.157 and 0.079.
    """

    def make_wing(xyz_les, chords, airfoil):
        return asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=xyz_le, chord=chord, airfoil=asb.Airfoil(airfoil))
                for xyz_le, chord in zip(xyz_les, chords)
            ],
        )

    wing = make_wing([[0, 0, 0], [0.1, 4, 0.1]], [1, 0.7], "naca2412")
    tail = make_wing([[4, 0, 0], [4, np.cosd(35), np.sind(35)]], [0.5, 0.5], "naca0010")
    aero = asb.AeroBuildup(
        asb.Airplane(wings=[wing, tail], xyz_ref=[0.3, 0, 0]),
        asb.OperatingPoint(velocity=60, alpha_deg=3),
    ).run_with_stability_derivatives(p=False, q=False, r=False)
    assert -aero["Cma"] / aero["CLa"] == pytest.approx(0.188, abs=0.015)
    assert aero["Cnb"] == pytest.approx(0.0447, rel=0.15)


@pytest.mark.parametrize("n_sections", [1, 8])
@pytest.mark.parametrize("aspect_ratio, lifting_line", [(4, -0.441), (12, -0.718)])
def test_roll_damping(aspect_ratio, lifting_line, n_sections):
    """
    Compares Clp with lifting-line theory (Glauert's series with 80 terms, and a lift slope of 1.08 * 2 pi), for flat
    wings. It is within 19% here, partly because the lift slope of the airfoil from the "xsmall" model is a little low:
    0.106 per degree at a Reynolds number of 2e6, and 0.110 in XFoil. With one effective aspect ratio for all loads, it
    was 52% and 20% too strong.
    """
    aero = asb.AeroBuildup(
        make_vee(aspect_ratio, dihedral=0, n_sections=n_sections),
        asb.OperatingPoint(velocity=60),
    ).run_with_stability_derivatives(alpha=False, beta=False, q=False, r=False)
    assert aero["Clp"] == pytest.approx(lifting_line, rel=0.2)


def test_number_of_sections_does_not_matter():
    """
    Splitting the sections of a tapered wing with one airfoil changes nothing, also not with roll, pitch and yaw rates.
    With the velocity at the center of each section only, `Clp`, `Cnp` and `Clr` of one section were 22% to 36% lower.
    """

    def run(n_sections):
        wing = make_vee(8, dihedral=4, airfoil="naca2412", taper=0.5, sweep=15).wings[0]
        return asb.AeroBuildup(
            asb.Airplane(
                wings=[wing.subdivide_sections(n_sections) if n_sections > 1 else wing],
                s_ref=0.5,
                c_ref=0.25,
                b_ref=2,
            ),
            asb.OperatingPoint(velocity=60, alpha_deg=3, beta_deg=2),
        ).run_with_stability_derivatives()

    one, many = run(1), run(6)
    for key in ("CL", "CD", "Cm", "CLa", "Cma", "Clb", "Clp", "Cnp", "Clr", "Cmq"):
        assert one[key] == pytest.approx(many[key], rel=3e-3), key


def test_tapered_wing_with_changing_airfoils_and_twist():
    """
    `AeroBuildup` models the straight surface between two cross-sections, so more sections on that surface change
    nothing. Before, each strip had the airfoil of one end (CL 0.270 instead of 0.317 without twist and sweep), and both
    strips of a section the mean twist of the section (Cm 16% off with this sweep and twist). With variables for the
    twist and the chord, the optimum gives the same numbers when it is evaluated again with numbers.
    """

    def make_airplane(tip_chord, tip_twist):
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec([0, 0, 0], 1, airfoil=asb.Airfoil("naca4412")),
                asb.WingXSec(
                    [2.3, 4, 0],
                    tip_chord,
                    twist_deg=tip_twist,
                    airfoil=asb.Airfoil("naca0012"),
                ),
            ],
        )
        return asb.Airplane(
            wings=[wing], xyz_ref=[1, 0, 0], s_ref=3, c_ref=0.7, b_ref=8
        )

    def run(airplane):
        return asb.AeroBuildup(
            airplane, asb.OperatingPoint(velocity=20, alpha_deg=3)
        ).run()

    airplane = make_airplane(0.3, -4)
    one = run(airplane)
    airplane.parts[0] = airplane.parts[0].subdivide_sections(10)
    many = run(airplane)
    for key in ("CL", "CD"):
        assert one[key] == pytest.approx(many[key], rel=3e-3), key
    # The blend of the airfoils' moments over each section is integrated at two points: 0.0008 off here
    assert one["Cm"] == pytest.approx(many["Cm"], abs=1e-3)

    opti = asb.Opti()
    tip_chord = opti.variable(0.3, lower_bound=0.1, upper_bound=1)
    tip_twist = opti.variable(-4.0, lower_bound=-8, upper_bound=8)
    aero = run(make_airplane(tip_chord, tip_twist))
    opti.subject_to(aero["CL"] == 0.4)
    opti.minimize(aero["CD"] + aero["Cm"] ** 2)
    solution = opti.solve(verbose=False)
    again = run(make_airplane(solution(tip_chord), solution(tip_twist)))
    for key in ("CL", "CD", "Cm"):
        assert again[key] == pytest.approx(solution(aero[key]), rel=1e-9), key


def test_rate_derivatives_of_a_tapered_wing():
    """
    Compares a wing with an aspect ratio of 6, a taper ratio of 0.5, 20 degrees of sweep and 5 degrees of dihedral, in one
    section per side, with AVL 3.40. The errors are +2%, -27% and -30%; with the velocity at the center of each section
    only, they were -28%, -56% and -50%.
    """
    airplane = make_wing_airplane(
        aspect_ratio=6, taper=0.5, sweep=20, dihedral=5, airfoil="naca2412"
    )
    aero = asb.AeroBuildup(
        airplane, asb.OperatingPoint(velocity=30, alpha_deg=3)
    ).run_with_stability_derivatives(alpha=False, beta=False, q=False)
    assert aero["Clp"] == pytest.approx(-0.4130, rel=0.05)
    assert aero["Cnp"] == pytest.approx(-0.0520, rel=0.33)
    assert aero["Clr"] == pytest.approx(0.1119, rel=0.35)


def level_turn(bank_deg, velocity, alpha_deg):
    """The body rates of a steady, level turn, with the pitch angle at the angle of attack [rad/s]."""
    rate = 9.81 * np.tand(bank_deg) / velocity
    return dict(
        p=-rate * np.sind(alpha_deg),
        q=rate * np.sind(bank_deg) * np.cosd(alpha_deg),
        r=rate * np.cosd(bank_deg) * np.cosd(alpha_deg),
    )


@pytest.mark.parametrize(
    "Analysis",
    [
        asb.AeroBuildup,
        functools.partial(asb.LiftingLine, spanwise_resolution=2),
        functools.partial(asb.NonlinearLiftingLine, spanwise_resolution=2),
    ],
    ids=["AeroBuildup", "LiftingLine", "NonlinearLiftingLine"],
)
@pytest.mark.parametrize(
    "rates",
    [{}, dict(q=0.5), level_turn(45, velocity=20, alpha_deg=4)],
    ids=["straight", "loop", "turn"],
)
@pytest.mark.parametrize("flap", [10, -10], ids=["cambered", "reflexed"])
def test_section_moments_do_no_work_in_rotation(Analysis, rates, flap):
    """
    In rotation, the power that the airplane gives the air, D V - omega . M, is that of the forces of its strips alone
    (lift, profile drag and, in `AeroBuildup`, induced drag), each with the velocity of the air where it acts: the air
    does no work on their pitching moments, as on a section in steady rotation (Lamb, Hydrodynamics, ch. VI). These
    forces are those of the same airplane whose sections have no moment, and so is its power, to rounding.

    This assumes the rate model of these analyses: a section meets the rotation as the flow that it gives at one
    point (two for the angle of attack of the lifting lines), and its lift and drag don't depend on its moment. In
    straight flight, the moments change no force, bit for bit.
    """

    def run(Airfoil):
        airplane = make_wing_airplane(
            aspect_ratio=6, taper=0.5, sweep=20, dihedral=5, flap=flap
        )
        for xsec in airplane.parts[0].xsecs:
            xsec.airfoil = Airfoil("naca0012")
        analysis = Analysis(airplane, op_point)
        return analysis, analysis.run()

    op_point = asb.OperatingPoint(velocity=20, alpha_deg=4, **rates)
    (_, with_moments), (twin, without_moments) = (
        run(AirfoilWithMoment),
        run(AirfoilWithoutMoment),
    )
    # Moments that matter: nose-down with the flap down, nose-up with the flap up (reflex)
    assert (without_moments["Cm"] - with_moments["Cm"]) * np.sign(flap) > 0.02
    if not rates:
        assert np.array_equal(with_moments["F_g"], without_moments["F_g"])
        return

    rotation_g = np.array([-op_point.p, op_point.q, -op_point.r])

    def power_over_airspeed(aero):  # [N]
        return aero["D"] - rotation_g @ np.array(aero["M_g"]) / op_point.velocity

    assert power_over_airspeed(with_moments) == pytest.approx(
        power_over_airspeed(without_moments), rel=1e-9
    )

    # The power of the forces alone
    if Analysis is asb.AeroBuildup:
        velocity_g = np.array(
            op_point.convert_axes(-20, 0, 0, from_axes="wind", to_axes="geometry")
        )
        power = 0
        for component in without_moments["wing_aero_components"]:
            for (force, xyz), D_induced in zip(
                component.sectional_loads, component.sectional_D_induced
            ):
                velocity = velocity_g + np.cross(xyz, rotation_g)  # Of the air there
                power += force @ velocity + D_induced * velocity_g @ velocity / 20
    else:
        # The force on each panel acts at its center, but that on its chordwise legs at their middles, where it is
        # normal to the flow, and so has no power: take it out.
        trailing_edges = [
            _get_points_on_strip(1, front, back, twin._wake_direction)
            for front, back in (
                (twin.front_left_vertices, twin.back_left_vertices),
                (twin.front_right_vertices, twin.back_right_vertices),
            )
        ]
        leg_forces, _ = _compute_chordwise_leg_loads(
            op_point=twin.op_point,
            xyz_ref=twin.xyz_ref,
            left_vortex_vertices=twin.left_vortex_vertices,
            right_vortex_vertices=twin.right_vortex_vertices,
            left_trailing_edge_vertices=trailing_edges[0],
            right_trailing_edge_vertices=trailing_edges[1],
            vortex_strengths=np.reshape(twin.vortex_strengths, (-1, 1)),
        )
        forces = twin.forces_geometry - np.concatenate(leg_forces, axis=1)
        power = np.sum(forces * twin.freestream_velocities)
    assert power_over_airspeed(with_moments) == pytest.approx(
        power / op_point.velocity, rel=1e-9
    )


@pytest.mark.parametrize(
    "aspect_ratio, dihedral, op_point, avl",
    [
        (8, 35, dict(alpha_deg=5), 0.0552),
        (4, 60, dict(beta_deg=5), 0.1176),
        (4, 45, dict(alpha_deg=3, beta_deg=5), 0.1289),
        (8, 0, dict(alpha_deg=5), 0.0410),
    ],
)
def test_induced_drag_of_equal_and_opposite_loads(
    aspect_ratio, dihedral, op_point, avl
):
    """
    Compares CDi / (CL^2 + CY^2 + (4 Cl)^2) with the Trefftz-plane result of AVL 3.40. It is 3% to 15% higher here. With
    one effective aspect ratio for all loads, it was 24% to 61% lower in the two cases with sideslip.
    """
    airplane = make_vee(aspect_ratio, dihedral)
    op_point = asb.OperatingPoint(velocity=60, **op_point)
    aero = asb.AeroBuildup(airplane, op_point).run()
    CDi = aero["D_induced"] / op_point.dynamic_pressure() / airplane.s_ref
    loads_squared = aero["CL"] ** 2 + aero["CY"] ** 2 + (4 * aero["Cl"]) ** 2
    assert CDi / loads_squared == pytest.approx(avl, rel=0.18)


@pytest.mark.parametrize(
    "aspect_ratio, dihedral, avl", [(4, 45, 0.02552), (4, 0, 0.02617), (8, 0, 0.03149)]
)
def test_induced_drag_due_to_roll_rate(aspect_ratio, dihedral, avl):
    """
    Compares CDi at a roll rate of 0.6 V / b with the Trefftz-plane result of AVL 3.40. It is 4% to 6% higher here.
    """
    airplane = make_vee(aspect_ratio, dihedral)
    op_point = asb.OperatingPoint(velocity=60)
    op_point.p = 0.6 * op_point.velocity / airplane.b_ref
    aero = asb.AeroBuildup(airplane, op_point).run()
    CDi = aero["D_induced"] / op_point.dynamic_pressure() / airplane.s_ref
    assert CDi == pytest.approx(avl, rel=0.09)


def test_induced_drag_with_winglets():
    """
    Compares the reduction of CDi / CL^2 due to vertical winglets with the Trefftz-plane result of AVL 3.40. The winglets
    have the chord of the wing, and a height of 10% of the half span.
    """

    def run(height):
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=xyz_le, chord=1, airfoil=asb.Airfoil("naca0010"))
                for xyz_le in ([0, 0, 0], [0, 4, 0], [0, 4, height])
            ],
        )
        aero = asb.AeroBuildup(
            asb.Airplane(wings=[wing], s_ref=8),
            asb.OperatingPoint(velocity=60, alpha_deg=4),
        ).run()
        return aero["D_induced"] / aero["CL"] ** 2

    assert run(0.4) / run(0) == pytest.approx(0.0367 / 0.0411, abs=0.03)


def test_wing_alone_has_the_drag_of_the_airplane():
    """The two ways to include the induced drag of a wing must agree."""
    airplane = make_vee(aspect_ratio=6, dihedral=20)
    analysis = asb.AeroBuildup(
        airplane, asb.OperatingPoint(velocity=50, alpha_deg=4, beta_deg=5, p=0.5)
    )
    aero = analysis.run()
    wing_aero = analysis.wing_aerodynamics(airplane.wings[0])
    assert wing_aero.D == pytest.approx(aero["D"], rel=1e-9)
    assert wing_aero.n_b == pytest.approx(aero["n_b"], rel=1e-9)


@pytest.mark.parametrize("dihedral", [0, 35, 90])
def test_gradient_with_respect_to_dihedral(dihedral):
    """The gradients must equal finite differences, also at the limits of the flow around a V."""

    def run(x):
        aero = asb.AeroBuildup(
            make_vee(4, x), asb.OperatingPoint(velocity=50, alpha_deg=4, beta_deg=3)
        ).run()
        return [aero[key] for key in ("L", "D", "Y", "l_b", "n_b")]

    x = cas.MX.sym("x")
    y = cas.vertcat(*run(x))
    gradient = cas.Function("gradient", [x], [cas.jacobian(y, x)])(dihedral).full()
    finite_difference = [
        (after - before) / 2e-3
        for after, before in zip(run(dihedral + 1e-3), run(dihedral - 1e-3))
    ]
    assert gradient[:, 0] == pytest.approx(finite_difference, rel=1e-4, abs=1e-3)


def test_gradients_of_twin_fins_with_a_fuselage():
    """The gradients with respect to the height, chord and position of vertical fins must equal finite differences."""

    def make_wing(xyz_les, chord):
        return asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(
                    xyz_le=xyz_le, chord=chord, airfoil=asb.Airfoil("naca0010")
                )
                for xyz_le in xyz_les
            ],
        )

    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[x, 0, 0], radius=radius)
            for x, radius in [(-1, 0.05), (0, 0.3), (2, 0.3), (4, 0.05)]
        ]
    )

    def run(x):
        height, chord, y = x[0], x[1], x[2]
        aero = asb.AeroBuildup(
            asb.Airplane(
                wings=[
                    make_wing([[0, 0, 0], [0, 4, 0]], chord=1),
                    make_wing([[4, y, 0], [4, y, height]], chord=chord),
                ],
                fuselages=[fuselage],
                xyz_ref=[0.3, 0, 0],
            ),
            asb.OperatingPoint(velocity=50, alpha_deg=4, beta_deg=3),
        ).run()
        return [aero[key] for key in ("L", "D", "Y", "m_b", "n_b")]

    x = cas.MX.sym("x", 3)
    y = cas.vertcat(*run(x))
    x0 = np.array([1.0, 0.5, 1.0])
    jacobian = cas.Function("jacobian", [x], [cas.jacobian(y, x)])(x0).full()
    for i, step in enumerate(1e-4 * np.eye(3)):
        finite_difference = np.array(run(x0 + step)) - np.array(run(x0 - step))
        assert jacobian[:, i] == pytest.approx(
            finite_difference / 2e-4, rel=1e-4, abs=1e-3
        )


@pytest.mark.parametrize("bend", [0, 5])
@pytest.mark.parametrize("dihedral", [88, 90, 92])
def test_induced_drag_of_toed_twin_fins(dihedral, bend):
    """
    Compares CDi with AVL 3.40, for twin fins that are toed by 4 degrees, with a distance of twice their height. The fins
    are straight, or have a small bend in the middle. Near 90 degrees of dihedral, nothing may jump. CDi is 16% higher
    here.
    """
    lower, upper = np.radians(dihedral - bend), np.radians(dihedral + bend)
    points = [
        [0, 1, 0],
        [0, 1 + 0.5 * np.cos(lower), 0.5 * np.sin(lower)],
        [
            0,
            1 + 0.5 * (np.cos(lower) + np.cos(upper)),
            0.5 * (np.sin(lower) + np.sin(upper)),
        ],
    ]
    fins = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=xyz_le, chord=0.5, twist_deg=4, airfoil=asb.Airfoil("naca0010")
            )
            for xyz_le in points
        ],
    )
    op_point = asb.OperatingPoint(velocity=60)
    aero = asb.AeroBuildup(asb.Airplane(wings=[fins], s_ref=1), op_point).run()
    CDi = aero["D_induced"] / op_point.dynamic_pressure()
    assert CDi == pytest.approx(0.00483, rel=0.2)


def get_normalized_induced_drag(points):
    """Get CDi / CL^2 of a wing with a half span of 4 m and a chord of 1 m, through the given points (y, z)."""
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, y, z], chord=1, airfoil=asb.Airfoil("naca0010"))
            for y, z in points
        ],
    )
    op_point = asb.OperatingPoint(velocity=60, alpha_deg=4)
    aero = asb.AeroBuildup(asb.Airplane(wings=[wing], s_ref=8), op_point).run()
    return aero["D_induced"] / op_point.dynamic_pressure() / 8 / aero["CL"] ** 2


@pytest.mark.parametrize(
    "points, avl",
    [
        ([[0, 0], [4, 0], [4, 1], [3, 1]], 0.0347),
        ([[0, 0], [4, 0], [4, 1], [0.4, 1]], 0.0345),
        ([[0, 0], [4, 0.5], [0, 1]], 0.0346),
    ],
)
def test_induced_drag_of_a_wing_that_folds_back(points, avl):
    """Compares two C-wings and a diamond, each drawn as one wing, with AVL 3.40. They are within 8% here."""
    assert get_normalized_induced_drag(points) == pytest.approx(avl, rel=0.12)


def test_induced_drag_of_a_box_wing():
    """
    A box wing, drawn as one wing, must have more induced drag than the optimum: 0.030 for a height of 1/8 of the span,
    with the approximation of Prandtl, "Induced Drag of Multiplanes", NACA TN 182, 1924. It must not jump as the box
    closes.
    """
    optimum = (1 + 0.45 / 8) / (1.04 + 2.81 / 8) / (np.pi * 8)
    drags = [
        get_normalized_induced_drag([[0, 0], [4, 0], [4, 1], [y, 1]])
        for y in (0.1, 0.01, 0)
    ]
    assert optimum < drags[-1] < 1.2 * optimum
    assert drags == pytest.approx([drags[-1]] * 3, rel=0.02)


def test_dihedral_in_optimization():
    """Finds the V-tail with the smallest area that has a given lift slope and side force slope."""
    opti = asb.Opti()
    dihedral = opti.variable(init_guess=20, lower_bound=0, upper_bound=90)
    span = opti.variable(init_guess=1, lower_bound=0.1)

    def make_tail(dihedral, span):
        return asb.Airplane(
            wings=[
                asb.Wing(
                    symmetric=True,
                    xsecs=[
                        asb.WingXSec(
                            xyz_le=[0, s * np.cosd(dihedral), s * np.sind(dihedral)],
                            chord=0.5,
                            airfoil=asb.Airfoil("naca0010"),
                        )
                        for s in (0, span)
                    ],
                )
            ],
            s_ref=1,
            c_ref=1,
            b_ref=1,
        )

    def run(dihedral, span):
        aero = asb.AeroBuildup(
            make_tail(dihedral, span),
            asb.OperatingPoint(velocity=50, alpha_deg=2, beta_deg=2),
        ).run()
        return aero["CL"], aero["CY"]

    CL, CY = run(dihedral, span)
    opti.minimize(span)
    opti.subject_to([CL >= 0.08, CY <= -0.05])
    sol = opti.solve(verbose=False)

    assert 30 < sol(dihedral) < 60
    assert run(sol(dihedral), sol(span)) == pytest.approx((0.08, -0.05), rel=1e-4)


def make_fin_on_fuselage(gap=0, radius=0.5, x=9):
    """Make a cylindrical fuselage, and a fin with a height of 2 m and a chord of 1 m on top of it."""
    return asb.Airplane(
        wings=[
            asb.Wing(
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[x, 0, radius + gap + z],
                        chord=1,
                        airfoil=asb.Airfoil("naca0012"),
                    )
                    for z in (0, 2)
                ]
            )
        ],
        fuselages=[
            asb.Fuselage(
                xsecs=[
                    asb.FuselageXSec(xyz_c=[x, 0, 0], radius=radius) for x in (0, 12)
                ]
            )
        ],
        s_ref=1,
        b_ref=1,
        c_ref=1,
    )


def get_side_force_of_fin(airplane):
    op_point = asb.OperatingPoint(velocity=50, beta_deg=3)
    aero = asb.AeroBuildup(airplane, op_point).run()
    return -aero["wing_aero_components"][0].Y


def test_fuselage_as_end_plate_of_a_fin():
    """
    The end-plate factor is known exactly in three limits of slender-body theory: no fuselage (1); a wall (8 = 2 for
    twice the span, * 2 for the reflected force, * 2 for the speed of the flow around the cylinder); and a cylinder
    whose radius is 20% of the height of the fin's tip above its axis, for which a numerical solution of the flow around
    the cross-section (by boundary elements) gives 2.241.
    """

    def factor(airplane):
        return asb.AeroBuildup(
            airplane, asb.OperatingPoint()
        )._end_plate_factor_of_fuselages(airplane.wings[0])

    assert factor(make_fin_on_fuselage(radius=1e-6)) == pytest.approx(1, abs=1e-4)
    assert factor(make_fin_on_fuselage(radius=1e6)) == pytest.approx(8, rel=1e-4)
    assert factor(make_fin_on_fuselage()) == pytest.approx(2.241, rel=1e-3)
    assert factor(make_fin_on_fuselage(gap=0.5)) == pytest.approx(1)  # One radius away

    # If a fuselage bends and tapers, its cross-section at the middle of the fin's root counts. At x = 9.5, it has its
    # center at z = 0.5, and a radius of 0.4, which is 20% again.
    tapered = make_fin_on_fuselage()
    tapered.parts[-1].xsecs = [  # The fuselage
        asb.FuselageXSec(xyz_c=xyz_c, radius=radius)
        for xyz_c, radius in [
            ((0, 0, 0), 0.1),
            ((8, 0, 0), 0.64),
            ((12, 0, 4 / 3), 0),
        ]
    ]
    assert factor(tapered) == pytest.approx(2.241, rel=1e-3)

    # The size of the fuselage in the direction of the fin counts: its height here, and its width for a fin on its side
    tall = make_fin_on_fuselage()
    for xsec in tall.parts[-1].xsecs:  # The fuselage
        xsec.width, xsec.height = 0.4, 1
    assert factor(tall) == pytest.approx(2.241, rel=1e-3)
    for xsec in tall.parts[-1].xsecs:
        xsec.width, xsec.height = 1, 0.4
    for xsec in tall.parts[0].xsecs:
        xsec.xyz_le = np.array([xsec.xyz_le[0], xsec.xyz_le[2], 0])
    assert factor(tall) == pytest.approx(2.241, rel=1e-3)

    on_fuselage = get_side_force_of_fin(make_fin_on_fuselage())
    alone = get_side_force_of_fin(make_fin_on_fuselage(gap=10))
    assert 1.3 < on_fuselage / alone < factor(make_fin_on_fuselage())


def test_fin_that_crosses_the_plane_of_symmetry():
    """
    Such a fin has parts on both sides of the airplane, but it is not a wing from tip to tip: the fuselage still acts as
    its end plate. With only rounding errors in y, nothing may change.
    """

    def analyze(y):
        airplane = make_fin_on_fuselage()
        for xsec, sign in zip(airplane.parts[0].xsecs, (-1, 1)):
            xsec.xyz_le = xsec.xyz_le + np.array([0, sign * y, 0])
        return asb.AeroBuildup(
            airplane, asb.OperatingPoint(velocity=50, beta_deg=5, p=0.5)
        ).run()

    centered, rounded, tilted = [analyze(y) for y in (0, 1e-17, 1e-3)]
    for key in ("CY", "Cl", "Cn", "CD"):
        assert rounded[key] == pytest.approx(centered[key], rel=1e-12)
    assert tilted["CY"] == pytest.approx(centered["CY"], rel=0.005)


def test_pointed_wing_tip():
    """A delta wing with a pointed tip must give almost the same results as with a very small tip."""
    pointed, blunt = [
        asb.AeroBuildup(
            make_wing_airplane(aspect_ratio=3, taper=taper, sweep=40),
            asb.OperatingPoint(velocity=50, alpha_deg=5),
        ).run()
        for taper in (0, 1e-6)
    ]
    for key in ("CL", "CD", "Cm"):
        assert pointed[key] == pytest.approx(blunt[key], rel=1e-3)


def test_zero_airspeed():
    """At zero airspeed, such as at the start of a takeoff, the forces and moments are zero instead of NaN."""
    aero = asb.AeroBuildup(
        make_whole_airplane(),
        asb.OperatingPoint(velocity=np.array([0.0, 20.0]), alpha_deg=3),
    ).run()
    for key in ("L", "D", "Y", "l_b", "m_b", "n_b"):
        assert np.all(np.isfinite(aero[key]))
        assert aero[key][0] == pytest.approx(0, abs=1e-12)
    assert aero["L"][1] > 0


def test_gradients_with_flow_along_the_normal_of_a_wing():
    """The gradients must be finite if the flow is exactly normal to a wing, such as the fin at 90 degrees of sideslip."""
    x = cas.MX.sym("x", 2)
    aero = asb.AeroBuildup(
        make_whole_airplane(),
        asb.OperatingPoint(velocity=20, alpha_deg=x[0], beta_deg=x[1]),
    ).run()
    y = cas.vertcat(aero["L"], aero["D"], aero["Y"], aero["m_b"], aero["n_b"])
    jacobian = cas.Function("jacobian", [x], [cas.jacobian(y, x)])

    for alpha, beta in ((0, 90), (90, 0), (0, 0), (180, 0)):
        assert np.all(np.isfinite(jacobian([alpha, beta]).full()))


def test_fuselage_is_no_end_plate_for_a_fin_behind_it():
    """The end-plate effect must fade out behind the end of the fuselage, and ahead of its nose, within one radius."""
    op_point = asb.OperatingPoint(velocity=50, beta_deg=3)
    factors = [
        asb.AeroBuildup(airplane, op_point)._end_plate_factor_of_fuselages(
            airplane.wings[0]
        )
        for airplane in (
            make_fin_on_fuselage(x=x - 0.5)  # The middle of the root is at x
            for x in (11, 12, 12.25, 12.5, 19, 0, -0.25, -0.5, -7)
        )
    ]
    assert factors[0] == factors[1] == pytest.approx(2.24, rel=1e-2)
    assert 1.5 < factors[2] < 2
    assert factors[3:5] == [1, 1]
    assert factors[5:] == pytest.approx(factors[1:5])


def test_sweep_in_sideslip_with_flow_from_behind():
    """
    With the flow from behind, the right wing of a swept-back airplane has more effective sweep in positive sideslip, so
    it must make less force than the left wing. In flow from the front, it must make more. (The normal force is upward at
    both of these angles of attack, so a positive Cl means that the left wing makes more force.)
    """
    from_front, from_behind = [
        asb.AeroBuildup(
            make_wing_airplane(sweep=30),
            asb.OperatingPoint(velocity=50, alpha_deg=alpha, beta_deg=10),
        ).run()
        for alpha in (5, 175)
    ]
    for aero in (from_front, from_behind):
        assert aero["F_b"][2] < 0
    assert from_front["Cl"] < -0.005
    assert from_behind["Cl"] > 0.001


def make_airplane_with_control_surfaces(
    aileron=0, slat=0, elevator=0, rudder=0, fin_airfoil="naca0012"
):
    """Make an airplane with a tapered wing, a tail and a fin."""

    def make_wing(xyz_les, chords, airfoil, control_surfaces, **kwargs):
        return asb.Wing(
            xsecs=[
                asb.WingXSec(
                    xyz_le=xyz_le,
                    chord=chord,
                    airfoil=asb.Airfoil(airfoil),
                    control_surfaces=control_surfaces if i == 1 else [],
                )
                for i, (xyz_le, chord) in enumerate(zip(xyz_les, chords))
            ],
            **kwargs,
        )

    return asb.Airplane(
        wings=[
            make_wing(
                [[0, 0, 0], [0, 2, 0.1], [0.3, 4, 0.2]],
                [1, 1, 0.6],
                "naca2412",
                [
                    asb.ControlSurface(symmetric=False, deflection_deg=aileron),
                    asb.ControlSurface(
                        trailing_edge=False, hinge_point=0.15, deflection_deg=slat
                    ),
                ],
                symmetric=True,
            ),
            make_wing(
                [[4, 0, 0], [4.1, 0.2, 0], [4.2, 1, 0]],
                [0.6, 0.6, 0.4],
                "naca0012",
                [asb.ControlSurface(deflection_deg=elevator)],
                symmetric=True,
            ),
            make_wing(
                [[4, 0, 0.1], [4.1, 0, 0.3], [4.3, 0, 1]],
                [0.6, 0.6, 0.4],
                fin_airfoil,
                [asb.ControlSurface(deflection_deg=rudder)],
            ),
        ],
        xyz_ref=[0.3, 0, 0],
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(aileron=5, slat=-5),
        dict(elevator=-5, rudder=5),
        dict(fin_airfoil="naca4412"),
    ],
)
def test_symmetric_flow(kwargs):
    """
    Without sideslip and rates, `AeroBuildup` analyzes only one side of a symmetric airplane. The results must be the same
    as those with a tiny sideslip, where it analyzes both sides.
    """
    airplane = make_airplane_with_control_surfaces(**kwargs)
    beta = np.array([0, 1e-9])  # The first point is analyzed as symmetric
    aero = asb.AeroBuildup(
        airplane, asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=beta)
    ).run()
    for key in ("CL", "CY", "CD", "Cl", "Cm", "Cn", "D_wave", "analysis_confidence"):
        assert aero[key][0] == pytest.approx(aero[key][1], rel=1e-7, abs=1e-9), key

    is_symmetric = kwargs in ({}, dict(elevator=-5))
    lateral = [abs(aero[key][0]) for key in ("CY", "Cl", "Cn")]
    assert (sum(lateral) < 1e-9) == is_symmetric


def test_deflections_that_are_arrays():
    """The deflections can be different at each operating point, also when computing stability derivatives."""

    def run(elevator):
        return asb.AeroBuildup(
            make_airplane_with_control_surfaces(elevator=elevator),
            asb.OperatingPoint(velocity=30, alpha_deg=3),
        ).run_with_stability_derivatives()

    elevator = np.array([-5.0, 0.0, 3.0])
    together, one_by_one = run(elevator), [run(x) for x in elevator]
    for key in ("CL", "CD", "Cm", "CLa", "Cma", "Cmq", "Clb"):
        assert together[key] == pytest.approx(
            np.array([aero[key] for aero in one_by_one]), rel=1e-6, abs=1e-7
        ), key


@pytest.mark.parametrize(
    "with_derivatives, max_calls, max_cases, max_nodes",
    [(False, 3, 22, 14_000), (True, 9, 192, 42_000)],
)
def test_cost(monkeypatch, with_derivatives, max_calls, max_cases, max_nodes):
    """
    A benchmark of `AeroBuildup` in an optimization, that counts work instead of seconds: the calls of NeuralFoil and the
    airfoils that these analyze per operating point, which take most of the time, and the nodes of the CasADi graph. If
    this fails, an analysis has become slower. Is it worth it? The size of the graph must not depend on the number of
    operating points, except that a few steps are written in another way for short arrays.
    """
    import neuralfoil as nf

    original = nf.get_aero_from_kulfan_parameters
    cases = []

    def counted(*args, **kwargs):
        cases.append(kwargs["alpha"].shape[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(nf, "get_aero_from_kulfan_parameters", counted)

    def get_n_nodes(airplane, n_points):
        opti = asb.Opti()
        velocity = opti.variable(init_guess=np.full(n_points, 20.0))
        alpha = opti.variable(init_guess=np.full(n_points, 3.0))
        analysis = asb.AeroBuildup(
            airplane, asb.OperatingPoint(velocity=velocity, alpha_deg=alpha)
        )
        if with_derivatives:
            aero = analysis.run_with_stability_derivatives()
            outputs = [aero[key] for key in ("L", "D", "Cm", "Cma", "Cnb", "Clp")]
        else:
            aero = analysis.run()
            outputs = [aero[key] for key in ("L", "D", "Cm")]
        outputs = [opti.casadi(x) for x in outputs]
        return cas.Function("f", cas.symvar(cas.vertcat(*outputs)), outputs).n_nodes()

    airplane = make_airplane_with_control_surfaces()
    n_nodes = get_n_nodes(airplane, n_points=7)
    assert n_nodes <= max_nodes
    assert len(cases) <= max_calls
    assert sum(cases) <= max_cases * 7

    # Compared from 30 points on: at 7, a sum of 8 parts of 7 elements is written in its other exact form, which changes the
    # size of the graph by 1.5% without growing with the points.
    if with_derivatives:  # A single wing is enough for what these add, and faster
        airplane = make_wing_airplane(airfoil="naca2412")
    n_nodes = get_n_nodes(airplane, n_points=30)
    assert get_n_nodes(airplane, n_points=60) == pytest.approx(n_nodes, rel=0.01)


@pytest.mark.parametrize("airfoils", [("naca2412", "naca2412"), ("naca2412", "sd7037")])
def test_symbolic_geometry_at_many_operating_points(airfoils):
    """CasADi and NumPy give the same, and CasADi's gradients match finite differences."""
    velocity = np.array([20.0, 30.0, 40.0])

    def run(x):  # Chord, half span, angle of attack
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(
                    xyz_le=[0, x[1] * y, 0],
                    chord=x[0] * (1 - 0.4 * y),
                    airfoil=asb.Airfoil(airfoil),
                )
                for y, airfoil in zip((0, 1), airfoils)
            ],
        )
        airplane = asb.Airplane(
            wings=[wing], xyz_ref=[0, 0, 0], s_ref=1, c_ref=1, b_ref=1
        )
        aero = asb.AeroBuildup(
            airplane, asb.OperatingPoint(velocity=velocity, alpha_deg=x[2])
        ).run_with_stability_derivatives(beta=False, p=False, r=False)
        return [aero[key] for key in ("L", "D", "m_b", "Cma")]

    from aerosandbox.numpy._dispatch import jacobian_of

    x0 = np.array([0.5, 2.0, 4.0])
    x = asb.Opti().variable(x0)
    value = np.get_value(np.concatenate(run(x)))
    assert value == pytest.approx(np.concatenate(run(x0)), rel=1e-6)
    jacobian = jacobian_of(lambda x: np.concatenate(run(x)), x0, like=x)

    step = 1e-4
    for i in range(3):
        dx = step * np.eye(3)[i]
        difference = (np.concatenate(run(x0 + dx)) - np.concatenate(run(x0 - dx))) / (
            2 * step
        )
        assert jacobian[:, i] == pytest.approx(difference, rel=2e-4, abs=2e-3)


def test_many_operating_points(monkeypatch):
    """
    For NumPy arrays, NeuralFoil gets the analyses in blocks: all in one call would need gigabytes of memory for some
    thousand operating points. The results are the same.
    """
    from aerosandbox.geometry.airfoil import _neuralfoil_block

    original = _neuralfoil_block._run
    cases = []

    def counted(X, n, *args, **kwargs):
        cases.append(n)
        return original(X, n, *args, **kwargs)

    monkeypatch.setattr(_neuralfoil_block, "_run", counted)

    def run(alpha, flap):
        airplane = make_wing_airplane(airfoil="naca2412", flap=flap)
        op_point = asb.OperatingPoint(velocity=30, alpha_deg=alpha, beta_deg=2)
        return asb.AeroBuildup(airplane, op_point).run_with_stability_derivatives()

    n = 1003  # Above 1000, each stability derivative has its own run
    alpha, flap = np.linspace(-5, 10, n), np.linspace(5, -5, n)
    many = run(alpha, flap)
    assert sum(cases) >= n  # With the derivatives, in one run
    assert max(cases) <= _neuralfoil_block.N_POINTS

    few = [0, 500, n - 1]
    aero = run(alpha[few], flap[few])
    for key in ("CL", "CD", "Cm", "Cn", "CLa", "Cnb", "Clp", "Cmq", "x_np"):
        assert many[key][few] == pytest.approx(aero[key], rel=1e-6, abs=1e-6), key


class TrippedAirfoil(asb.Airfoil):
    def get_aero_from_neuralfoil(self, *args, **kwargs):
        kwargs.update(xtr_upper=0.05, xtr_lower=0.05)
        return super().get_aero_from_neuralfoil(*args, **kwargs)


def test_airfoil_with_its_own_method(monkeypatch):
    """
    If an airfoil has its own `get_aero_from_neuralfoil()`, AeroBuildup uses that. This is how to trip the boundary layer.

    The results have to be the same as if NeuralFoil itself did so for all airfoils.
    """
    original = asb.Airfoil.get_aero_from_neuralfoil

    def get_tripped(self, *args, **kwargs):
        return original(self, *args, **{**kwargs, "xtr_upper": 0.05, "xtr_lower": 0.05})

    def make_airplane(airfoil_class):
        airfoils = [airfoil_class("naca2412"), airfoil_class("naca0010")]

        def make_wing(x, span, airfoil, **kwargs):
            surface = asb.ControlSurface(deflection_deg=3, **kwargs)
            return asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[x, 0, 0],
                        chord=1,
                        airfoil=airfoil,
                        control_surfaces=[surface],
                    ),
                    asb.WingXSec(xyz_le=[x, span, 0], chord=0.8, airfoil=airfoil),
                ],
            )

        return asb.Airplane(
            wings=[
                make_wing(0, 5, airfoils[0], symmetric=False),
                make_wing(5, 1.5, airfoils[1]),
            ]
        )

    airplane = make_airplane(TrippedAirfoil)

    def get_results(airplane):
        op_point = asb.OperatingPoint(
            velocity=20, alpha_deg=np.array([-4, 4, 12]), beta_deg=3
        )
        return asb.AeroBuildup(airplane, op_point).run_with_stability_derivatives()

    results = get_results(airplane)
    with monkeypatch.context() as m:
        m.setattr(asb.Airfoil, "get_aero_from_neuralfoil", get_tripped)
        expected = get_results(make_airplane(asb.Airfoil))
    for key in ("CL", "CD", "Cl", "Cm", "Cn", "CLa", "Clb", "Clp", "x_np", "D_wave"):
        assert results[key] == pytest.approx(expected[key], rel=1e-6), key

    ### The drag rises by as much as that of the airfoil
    airfoil_CDs = [
        airfoil.get_aero_from_neuralfoil(alpha_deg=1.5, Re=1.2e6, model_size="small")[
            "CD"
        ]
        for airfoil in (asb.Airfoil("naca2412"), airplane.wings[0].xsecs[0].airfoil)
    ]
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=2)
    clean, tripped = [
        asb.AeroBuildup(a, op_point).run()["D_profile"] / op_point.dynamic_pressure()
        for a in (make_airplane(asb.Airfoil), airplane)
    ]
    area = sum(wing.area() for wing in airplane.wings)
    assert tripped - clean == pytest.approx(
        (airfoil_CDs[1] - airfoil_CDs[0]) * area, rel=0.15
    )

    ### CasADi, with two angles of attack and the deflection as variables
    x = cas.MX.sym("x", 3)
    airplane.wings = airplane.wings[:1]
    x0 = np.array([-4.0, 2.0, 3.0])

    def get_CD(x):
        airplane.parts[0].xsecs[0].control_surfaces[0].deflection_deg = x[2]
        op_point = asb.OperatingPoint(velocity=20, alpha_deg=x[:2])
        return asb.AeroBuildup(airplane, op_point).run()["CD"]

    CD = get_CD(x)
    values, jacobian = [
        y.full() for y in cas.Function("f", [x], [CD, cas.jacobian(CD, x)])(x0)
    ]
    assert values[:, 0] == pytest.approx(get_CD(x0), rel=1e-6)
    step = 1e-3 * np.array([1, -2, 3])  # A step in all variables at once
    difference = (get_CD(x0 + step) - get_CD(x0 - step)) / 2
    assert jacobian @ step == pytest.approx(difference, rel=1e-3)


@pytest.mark.parametrize(
    "alpha, Analysis",
    [
        (2, asb.AeroBuildup),
        (np.linspace(-2, 6, 3), asb.AeroBuildup),
        (2, functools.partial(asb.LiftingLine, spanwise_resolution=1)),
    ],
    ids=["AeroBuildup", "AeroBuildup, 3 points", "LiftingLine"],
)
def test_airfoil_method_that_takes_only_scalars(alpha, Analysis):
    """
    For a single operating point, an airfoil's own method gets numbers, also for the stability derivatives, which then come
    from finite differences, with a warning. For several, it is called for each of them if it does not take arrays.
    `Trim` works with it, too.
    """

    class AirfoilWithStallDrag(asb.Airfoil):
        def get_aero_from_neuralfoil(self, *, alpha_deg, **kwargs):
            aero = super().get_aero_from_neuralfoil(alpha_deg=alpha_deg, **kwargs)
            if float(alpha_deg) > 10:
                aero["CD"] += 0.1
            return aero

    def make_airplane(airfoil):
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=airfoil) for y in (0, 3)
            ],
        )
        tail = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(
                    xyz_le=[3, y, 0],
                    chord=0.5,
                    airfoil=asb.Airfoil("naca0010"),
                    control_surfaces=[asb.ControlSurface(name="e")],
                )
                for y in (0, 1)
            ],
        )
        return asb.Airplane(wings=[wing, tail])

    def get_aero(airfoil):
        return Analysis(
            make_airplane(airfoil), asb.OperatingPoint(velocity=20, alpha_deg=alpha)
        ).run_with_stability_derivatives()

    expected = get_aero(asb.Airfoil("naca2412"))
    with pytest.warns(UserWarning, match="needs numbers"):
        aero = get_aero(AirfoilWithStallDrag("naca2412"))
    for key in ("CL", "CD", "CLa", "Cma", "Clb", "Clp"):
        assert aero[key] == pytest.approx(expected[key], rel=1e-5), key

    if np.ndim(alpha) == 0:
        trims = [
            asb.Trim(
                airplane=make_airplane(airfoil),
                op_point=asb.OperatingPoint(velocity=20),
                mass_props=asb.MassProperties(mass=20, x_cg=0.4),
                controls=["e"],
                analysis=Analysis,
            )
            for airfoil in (asb.Airfoil("naca2412"), AirfoilWithStallDrag("naca2412"))
        ]
        assert np.get_value(trims[1].op_point.alpha_deg) == pytest.approx(
            np.get_value(trims[0].op_point.alpha_deg), rel=1e-6
        )


# The analysis's default transition, also as other numbers equal to it, does not reach the method, which sets its own
@pytest.mark.parametrize(
    "xtr_default", [1.0, np.float32(1), np.int64(1), np.array(1.0)]
)
def test_airfoil_method_with_a_value_for_each_operating_point(xtr_default):
    """The method gets all operating points in each call. So the results are those of one point after the other."""

    class AirfoilTrippedAtEachPoint(asb.Airfoil):
        def __init__(self, name, xtr):
            super().__init__(name)
            self.xtr = xtr

        def get_aero_from_neuralfoil(self, **kwargs):
            return super().get_aero_from_neuralfoil(**kwargs, xtr_upper=self.xtr)

    def get_aero(xtr, beta):
        airplane = asb.Airplane(
            wings=[
                asb.Wing(
                    symmetric=symmetric,
                    xsecs=[
                        asb.WingXSec(xyz_le=[x, 0, 0], chord=1, airfoil=airfoil),
                        asb.WingXSec(xyz_le=tip, chord=0.6, airfoil=airfoil),
                    ],
                )
                for x, tip, airfoil, symmetric in [
                    (0, [0, 4, 0], AirfoilTrippedAtEachPoint("naca4412", xtr), True),
                    (5, [5, 1, 0], AirfoilTrippedAtEachPoint("naca0012", xtr), True),
                    (5, [5, 0, 1], asb.Airfoil("naca0012"), False),
                ]
            ]
        )
        return asb.AeroBuildup(
            airplane,
            asb.OperatingPoint(velocity=20, alpha_deg=-3, beta_deg=beta),
            xtr_upper=xtr_default,
        ).run_with_stability_derivatives(p=False, q=False, r=False)

    xtr, beta = [0.05, 0.6, 1.0], [0.0, 0.0, 5.0]
    aero = get_aero(xtr, np.array(beta))
    for i in range(3):
        expected = get_aero(xtr[i], beta[i])
        for key in ("CL", "CD", "Cm", "Cn", "CLa", "Cma", "Cnb"):
            assert aero[key][i] == pytest.approx(expected[key], rel=1e-6, abs=1e-9), key


def test_airfoil_method_that_replaces_neuralfoil():
    """
    An airfoil with a table needs no shape that NeuralFoil can handle. Its drag is what the table says. Here, the
    results have a value for each operating point, of which there are more than fit into one block of analyses.
    """
    n = 2500

    class AirfoilWithTable(asb.KulfanAirfoil):
        def __init__(self):
            super().__init__(
                name="Table",
                lower_weights=-0.1 * np.ones(6),
                upper_weights=0.1 * np.ones(6),
            )

        def get_aero_from_neuralfoil(self, *, alpha_deg, **kwargs):
            return {"CL": 0.1 * alpha_deg, "CD": np.linspace(0.01, 0.02, n), "CM": 0}

    airfoil = AirfoilWithTable()
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=airfoil) for y in (0, 3)
        ],
    )
    airplane = asb.Airplane(wings=[wing])
    op_point = asb.OperatingPoint(velocity=270, alpha_deg=np.linspace(0, 4, n))
    aero = asb.AeroBuildup(airplane, op_point).run()
    CD_profile = aero["D_profile"] / op_point.dynamic_pressure() / airplane.s_ref
    assert CD_profile == pytest.approx(np.linspace(0.01, 0.02, n), rel=1e-6)
    assert np.all(aero["D_wave"] == 0)
    # A smooth minimum of the strips' confidences of 1, at most 0.01 below
    assert np.all(
        (0.99 <= aero["analysis_confidence"]) & (aero["analysis_confidence"] <= 1)
    )


def test_symmetric_airfoil_with_lift_from_its_own_method():
    """Such an airfoil has no camber, but its zero-lift angle has to come from its own method."""

    class ShiftedAirfoil(asb.Airfoil):
        def get_aero_from_neuralfoil(self, *, alpha_deg, **kwargs):
            return super().get_aero_from_neuralfoil(alpha_deg=alpha_deg + 2, **kwargs)

    def get_CL(airfoil, alpha):
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=airfoil) for y in (0, 3)
            ],
        )
        return asb.AeroBuildup(
            asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=20, alpha_deg=alpha)
        ).run()["CL"]

    assert get_CL(ShiftedAirfoil("naca0012"), alpha=1) == pytest.approx(
        get_CL(asb.Airfoil("naca0012"), alpha=3), rel=0.01
    )


def make_wing_both_ways(right_half, deflections, has_root=True):
    """
    Make a wing as one half with `symmetric=True`, and from tip to tip.

    `right_half` has the leading edge, chord, twist and airfoil of each cross-section, and `deflections` those of the
    control surfaces of each section, on the right and on the left side. These are equal or opposite.
    """
    deflections = [*deflections, (0, 0)]

    def make_xsec(i, side, section, symmetric):
        (x, y, z), chord, twist, airfoil = right_half[i]
        right, left = deflections[section]
        return asb.WingXSec(
            xyz_le=[x, side * y, z],
            chord=chord,
            twist_deg=twist,
            airfoil=asb.Airfoil(airfoil),
            control_surfaces=[
                asb.ControlSurface(
                    deflection_deg=right if side == 1 else left, symmetric=symmetric
                )
            ],
        )

    n = len(right_half)
    half = [
        make_xsec(i, side=1, section=i, symmetric=right == left)
        for i, (right, left) in enumerate(deflections)
    ]
    # A control surface belongs to the section after its cross-section, which is the next one inwards on the left side
    full = [make_xsec(i, -1, section=i - 1, symmetric=True) for i in range(1, n)][::-1]
    full += [make_xsec(i, 1, section=i, symmetric=True) for i in range(n)]
    if not has_root:
        del full[n - 1]
    return asb.Wing(symmetric=True, xsecs=half), asb.Wing(xsecs=full)


@pytest.mark.parametrize("has_tail", [False, True])
@pytest.mark.parametrize(
    "right_half, deflections, has_root",
    [
        (
            [([0, 0, 0], 1, 0, "naca2412"), ([2.8, 4, 0], 0.4, 0, "naca2412")],
            [(5, -5)],
            True,
        ),
        (
            [([0, 0, 0], 1, 0, "naca2412"), ([1, 4, 1.4], 0.6, -2, "naca0012")],
            [(3, 3)],
            True,
        ),
        (
            [
                ([0, 0, 0], 1, 0, "naca2412"),
                ([1, 4, 0], 0.6, 1, "sd7037"),
                ([1.2, 4, 1], 0.4, 0, "naca0012"),
            ],
            [(4, 4), (6, -6)],
            True,
        ),
        (  # A C-wing with a straight middle section that is not split at the root
            [
                ([0, 0, 0], 1, 1, "naca2412"),
                ([0, 1, 0], 1, 1, "naca2412"),
                ([1, 4, 0.3], 0.6, 0, "naca2412"),
                ([1.2, 4, 1], 0.4, 0, "naca0012"),
                ([1.4, 3, 1], 0.3, 0, "naca0012"),
            ],
            [(2, 2), (5, -5), (0, 0), (0, 0)],
            False,
        ),
        (  # A single section from tip to tip
            [([0, 0, 0], 1, 1, "naca2412"), ([0, 4, 0], 1, 1, "naca2412")],
            [(0, 0)],
            False,
        ),
    ],
    ids=["swept", "dihedral", "winglets", "C-wing", "one section"],
)
def test_wing_given_from_tip_to_tip(right_half, deflections, has_root, has_tail):
    """
    A wing given from tip to tip (`symmetric=False`) must give the same results as one half with `symmetric=True`. It used
    to be analyzed as an unswept one, and then as one that is flattened out, with 10% too little drag with winglets, and
    30% too much roll damping and side force.
    """
    others, fuselages = [], []
    if has_tail:
        airfoil = asb.Airfoil("naca0012")
        others = [
            asb.Wing(
                symmetric=symmetric,
                xsecs=[
                    asb.WingXSec(xyz_le=[6, 0, 0.3], chord=0.6, airfoil=airfoil),
                    asb.WingXSec(xyz_le=tip, chord=0.4, airfoil=airfoil),
                ],
            )
            for symmetric, tip in [(True, [6.2, 1.5, 0.3]), (False, [6.4, 0, 1.6])]
        ]
        fuselages = [
            asb.Fuselage(
                xsecs=[
                    asb.FuselageXSec(xyz_c=[x, 0, 0], radius=radius)
                    for x, radius in [(-2, 0.05), (-1, 0.4), (3, 0.4), (7, 0.1)]
                ]
            )
        ]

    half, full = [
        asb.AeroBuildup(
            asb.Airplane(
                wings=[wing, *others],
                fuselages=fuselages,
                s_ref=5.6,
                c_ref=0.75,
                b_ref=8,
            ),
            asb.OperatingPoint(
                velocity=50,
                alpha_deg=np.array([4, 4, 3, 14]),
                beta_deg=np.array([0, 5, -4, 0]),
                p=np.array([0, 0, 0.5, 0]),
                q=np.array([0, 0, 0.3, 0]),
                r=np.array([0, 0, 0.2, 0]),
            ),
        ).run_with_stability_derivatives()
        for wing in make_wing_both_ways(right_half, deflections, has_root)
    ]
    coefficients = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
    for key in coefficients:
        assert full[key] == pytest.approx(half[key], rel=1e-9, abs=1e-12)
    for key in [k + v for k in coefficients for v in "abpqr"]:
        assert full[key] == pytest.approx(half[key], rel=1e-6, abs=1e-7)


def test_wing_given_from_tip_to_tip_in_optimization():
    """
    With variables in the geometry, nobody can tell that both halves are mirror images. The results and their gradients
    must be the same anyway.
    """
    x0 = np.array([4, 0.8, 0.7])
    symbols = [cas.MX.sym(name) for name in "yzx"]
    y, z, x = [from_casadi(symbol, value) for symbol, value in zip(symbols, x0)]
    variables = cas.vertcat(*symbols)

    def make_function(wing):
        aero = asb.AeroBuildup(
            asb.Airplane(wings=[wing], s_ref=5, c_ref=1, b_ref=8),
            asb.OperatingPoint(velocity=50, alpha_deg=3, beta_deg=4, p=0.2, r=0.1),
        ).run()
        outputs = cas.vertcat(*[aero[k] for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn")])
        hessian, _ = cas.hessian(to_casadi(aero["CD"]), variables)
        return cas.Function(
            "f", symbols, [outputs, cas.jacobian(outputs, variables), hessian]
        )

    def make_wings(has_root):
        return make_wing_both_ways(
            [
                ([0, 0, 0], 1, 0, "naca2412"),
                ([0, 0.3 * y, 0], 1, 0, "naca2412"),
                ([x, y, z], 0.5, 0, "naca2412"),
            ],
            deflections=[(0, 0), (3, -3)],
            has_root=has_root,
        )

    half, full = [make_function(wing) for wing in make_wings(has_root=True)]
    without_root = make_function(make_wings(has_root=False)[1])
    expected = half(*x0)
    for function in (full, without_root):
        for a, b in zip(function(*x0), expected):
            assert np.array(a) == pytest.approx(np.array(b), rel=1e-7, abs=1e-10)

    for i, step in enumerate(1e-5 * np.eye(3)):
        difference = np.array(half(*(x0 + step))[0] - half(*(x0 - step))[0]) / 2e-5
        assert np.array(expected[1][:, i]) == pytest.approx(
            difference, rel=1e-3, abs=1e-6
        )


@pytest.mark.parametrize(
    "init_guess, get_ends, tolerance",
    [
        (4, lambda y: (-y, 0.75 * y), 1e-9),
        (4, lambda y: (0.125 * y, y), 0.01),
        (-4, lambda y: (y, 3), 1e-9),
    ],
    ids=["two halves", "one side", "negative variable"],
)
def test_wing_with_variables_on_both_or_one_side(init_guess, get_ends, tolerance):
    """
    If the y coordinates of both tips are variables, the wing can be on both sides of the airplane or on one. The results
    must be those for the same numbers. On one side, they differ slightly: the initial guess must not decide the number of
    strips and vortices, so the wing always gets those of one with two halves, which are finer.
    """
    opti = asb.Opti()

    def analyze(y_first, y_last):
        airfoil = asb.Airfoil("naca2412")
        return asb.AeroBuildup(
            asb.Airplane(
                wings=[
                    asb.Wing(
                        xsecs=[
                            asb.WingXSec(xyz_le=xyz_le, chord=1, airfoil=airfoil)
                            for xyz_le in ([0, y_first, 0], [0.5, y_last, 0.4])
                        ]
                    ),
                    asb.Wing(
                        symmetric=True,
                        xsecs=[
                            asb.WingXSec(xyz_le=[6, y, 0.3], chord=0.6, airfoil=airfoil)
                            for y in (0, 1)
                        ],
                    ),
                ],
                s_ref=8,
                c_ref=1,
                b_ref=8,
            ),
            asb.OperatingPoint(velocity=50, alpha_deg=3, beta_deg=4, p=0.2),
        ).run()

    symbolic = analyze(*get_ends(opti.variable(init_guess=init_guess)))
    numeric = analyze(*get_ends(init_guess))
    for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        value = opti.debug.value(symbolic[key], opti.initial())
        assert value == pytest.approx(numeric[key], rel=tolerance, abs=tolerance / 100)


@pytest.mark.parametrize(
    "points, chords, CD_induced, Cl",
    [
        ([(-2.31, -4, 0), (2.31, 4, 0)], [0.8, 0.8], 0.0031, -0.0370),
        ([(0, -5, 0), (0, 0, 0), (0, 3, 0)], [1, 1, 1], 0.0032, -0.0232),
        ([(0, -4, 0), (0, 0, 0), (0, 3.6, 1.7)], [1, 1, 1], 0.0042, -0.0386),
        ([(0, -4, 0), (0, 4, 0), (0.3, 4.1, 1.2)], [1, 1, 0.7], 0.0046, -0.0562),
        ([(0, -4, -1.5), (0, 4, 1.5)], [1, 1], 0.0049, -0.0522),
    ],
    ids=["oblique", "longer left", "dihedral right", "winglet right", "banked"],
)
def test_roll_damping_of_wings_whose_halves_differ(points, chords, CD_induced, Cl):
    """
    The rolling moment and the induced drag of wings that roll, from AVL 3.40 (with `cl_alpha_factor=1`, from the
    Trefftz plane). AeroBuildup gives up to 21% more, as for symmetric wings. It gave up to 100% more moment, and only 34%
    to 62% of the induced drag, when it did not tell the equal and the opposite loads of the two halves apart.
    """
    airfoil = asb.Airfoil("naca0012")
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                xsecs=[
                    asb.WingXSec(xyz_le=xyz_le, chord=chord, airfoil=airfoil)
                    for xyz_le, chord in zip(points, chords)
                ]
            )
        ],
        xyz_ref=[0.25, 0, 0],
        s_ref=8,
        c_ref=1,
        b_ref=8,
    )
    op_point = asb.OperatingPoint(velocity=50, alpha_deg=3, p=1)
    aero = asb.AeroBuildup(airplane, op_point).run()
    assert aero["Cl"] == pytest.approx(1.1 * Cl, rel=0.12)
    assert aero["D_induced"] / op_point.dynamic_pressure() / 8 == pytest.approx(
        CD_induced, rel=0.1
    )


@pytest.mark.parametrize(
    "Analysis", [asb.AeroBuildup, asb.LiftingLine, asb.NonlinearLiftingLine]
)
def test_negative_airspeed_or_chord_gives_nan(Analysis):
    """
    These inputs make no sense, so an optimizer must not get forces for them. Otherwise, trajectories without a lower
    bound on the speed ended with an airplane that flies backwards.
    """
    opti = asb.Opti()
    velocity = opti.variable(init_guess=20, scale=1)
    tip_chord = opti.variable(init_guess=0.5, scale=1)

    airfoil = asb.Airfoil("naca2412")
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1, airfoil=airfoil),
            asb.WingXSec(xyz_le=[0, 4, 0], chord=tip_chord, airfoil=airfoil),
        ],
    )
    is_implicit = Analysis is asb.NonlinearLiftingLine
    aero = Analysis(
        asb.Airplane(wings=[wing]),
        asb.OperatingPoint(velocity=velocity, alpha_deg=3),
        **({} if Analysis is asb.AeroBuildup else dict(spanwise_resolution=2)),
        **(dict(opti=opti) if is_implicit else {}),
    ).run()
    opti.minimize(aero["L"])  # Without this, `opti.x` leaves out the variables
    get_lift = cas.Function("get_lift", [opti.x], [aero["L"]])
    x0 = opti.debug.value(opti.x, opti.initial())

    def lift(velocity, tip_chord):
        # `NonlinearLiftingLine` also has vortex strengths. Any will do, since nothing is solved.
        return float(get_lift(np.concatenate([[velocity, tip_chord], x0[2:] + 1])))

    assert lift(20, 0.5) > 100
    assert np.isnan(lift(-20, 0.5))
    assert np.isnan(lift(20, -0.1))
    if not is_implicit:
        assert lift(0, 0.5) == pytest.approx(0, abs=1e-9)
        assert lift(20, 0) > 100


##### An added velocity, such as the slipstream of a propeller


def get_loads(aero: dict) -> np.ndarray:
    return np.concatenate([np.ravel(aero["F_g"]), np.ravel(aero["M_g"])])


def uniform(velocity):
    return lambda points: np.ones_like(points) * velocity


# The coefficients in still air divide by zero
@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
def test_added_velocity_like_a_change_of_the_freestream():
    """
    A uniform `added_velocity` gives the loads of the same change of the freestream, on wings and a fuselage, with their
    Reynolds and Mach numbers; also in still air, where it is the only wind, and where it cancels the freestream. A field
    of zero changes nothing, bit for bit.
    """
    airplane = make_whole_airplane()
    state: dict[str, Any] = dict(velocity=20, alpha_deg=4, beta_deg=3)
    change = np.array([0.7, -0.4, 1.1])  # In geometry axes: aft, right, up
    u, v, w = (
        asb.OperatingPoint(**state).compute_freestream_velocity_geometry_axes() + change
    )
    speed = np.sqrt(u**2 + v**2 + w**2)
    changed = asb.OperatingPoint(
        velocity=speed, alpha_deg=np.arctan2d(w, u), beta_deg=np.arcsind(-v / speed)
    )
    expected = asb.AeroBuildup(airplane, changed).run()
    aero = asb.AeroBuildup(
        airplane, asb.OperatingPoint(**state), added_velocity=uniform(change)
    ).run()
    scale = np.max(np.abs(get_loads(expected)))
    assert get_loads(aero) == pytest.approx(
        get_loads(expected), rel=1e-12, abs=1e-12 * scale
    )
    assert aero["D_induced"] == pytest.approx(expected["D_induced"], rel=1e-12)

    # In still air, the field is the wind, whatever the angle of attack of `op_point`
    expected = get_loads(
        asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=12)).run()
    )
    aero = asb.AeroBuildup(
        airplane,
        asb.OperatingPoint(velocity=0, alpha_deg=3),
        added_velocity=uniform(np.array([12.0, 0, 0])),
    ).run()
    assert get_loads(aero) == pytest.approx(
        expected, rel=1e-12, abs=1e-12 * np.max(np.abs(expected))
    )

    # A tailwind of the speed of flight: the field cancels the freestream, and nothing is NaN
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=7.3, beta_deg=1.7)
    tailwind = -op_point.compute_freestream_velocity_geometry_axes()
    aero = asb.AeroBuildup(airplane, op_point, added_velocity=uniform(tailwind)).run()
    assert get_loads(aero) == pytest.approx(0, abs=1e-9)

    op_point = asb.OperatingPoint(**state, p=0.1, q=0.2, r=-0.1)
    aero = asb.AeroBuildup(airplane, op_point).run()
    with_zeros = asb.AeroBuildup(
        airplane, op_point, added_velocity=lambda points: 0 * points
    ).run()
    for key in ("F_g", "M_g", "CL", "CD", "Cl", "D_induced", "analysis_confidence"):
        assert np.all(np.array(with_zeros[key]) == np.array(aero[key])), key


def test_added_velocity_of_a_rotation():
    """
    The field of a rotation, `omega x (r - xyz_ref)`, gives each strip the angles and speed of the rotation rates, and so
    the same loads, except for those that follow the wind without the rotation: the Reynolds and Mach
    numbers, which an airfoil of thin-airfoil theory and an incompressible fluid leave out here, and the induced drag,
    whose dynamic pressure and direction follow the field but not the rates.
    """

    class ThinAirfoil(asb.Airfoil):  # At any Reynolds number
        def get_aero_from_neuralfoil(self, *, alpha_deg, **kwargs):
            alpha = np.radians(alpha_deg) + 0.03
            return {
                "CL": np.pi * np.sin(2 * alpha),
                "CD": 0.01 + 0 * alpha,
                # No moment: in rotation, a moment gets a force that the field does not give
                "CM": 0 * alpha,
            }

    airfoil = ThinAirfoil("naca2412")

    def make_wing(points, chords, **kwargs):
        return asb.Wing(
            xsecs=[
                asb.WingXSec(xyz_le=xyz_le, chord=chord, airfoil=airfoil)
                for xyz_le, chord in zip(points, chords)
            ],
            **kwargs,
        )

    airplane = asb.Airplane(
        wings=[
            make_wing([[-0.25, 0, 0], [0.6, 2.5, 0.2]], [1, 0.5], symmetric=True),
            make_wing([[3, 0, 0], [3.3, 0, 0.8]], [0.5, 0.3]),  # A fin
        ],
        xyz_ref=[0.3, 0, 0.1],
    )
    fluid = asb.UniformFluid(
        density=1.2, dynamic_viscosity=1.8e-5, speed_of_sound=np.inf, pressure=1e5
    )
    state: dict[str, Any] = dict(velocity=20, alpha_deg=4, beta_deg=3, atmosphere=fluid)
    p, q, r = 0.3, -0.2, 0.25
    rotation = -np.array([-p, q, -r])  # In geometry axes
    expected = asb.AeroBuildup(
        airplane, asb.OperatingPoint(**state, p=p, q=q, r=r)
    ).run()
    aero = asb.AeroBuildup(
        airplane,
        asb.OperatingPoint(**state),
        added_velocity=lambda points: np.cross(rotation, points - airplane.xyz_ref),
    ).run()
    for wing, expected_wing in zip(
        aero["wing_aero_components"], expected["wing_aero_components"]
    ):  # Without the induced drag
        for key in ("F_g", "M_g", "sectional_circulations"):
            value, expected_value = (
                np.array(getattr(wing, key)),
                np.array(getattr(expected_wing, key)),
            )
            assert value == pytest.approx(
                expected_value, rel=1e-12, abs=1e-12 * np.max(np.abs(expected_value))
            )
    assert aero["D_induced"] == pytest.approx(expected["D_induced"], rel=0.03)


def make_gust(amplitude, y, width, headwind):
    """An upwash of `amplitude` around y = `y`, and a headwind. The numbers may be variables or tensors."""

    def gust(points):
        w = np.multiply(
            amplitude, np.exp(-(np.multiply(np.add(points[:, 1], -y), 1 / width) ** 2))
        )
        return np.stack([np.add(0 * w, headwind), 0 * w, w], axis=1)

    return gust


@pytest.mark.parametrize("library", ["Opti", "torch", "jax"])
def test_derivatives_by_the_added_velocity(library):
    """The derivatives of the loads by the parameters of a field equal central differences, in each library."""
    airplane = make_whole_airplane()
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=3, beta_deg=2)
    x = np.array([1.5, 1.0, 0.8, 2.0])
    keys = ("CL", "CD", "CY", "Cl", "Cm", "Cn")

    def run(x):
        aero = asb.AeroBuildup(airplane, op_point, added_velocity=make_gust(*x)).run()
        return np.stack([aero[key] for key in keys])

    if library == "Opti":
        jacobian = np.zeros((len(keys), len(x)))
        for i in range(len(keys)):  # The sensitivities of each result
            opti = asb.Opti()
            parameters = [opti.parameter(value) for value in x]
            opti.minimize(run(parameters)[i])
            sol = opti.solve(verbose=False)
            jacobian[i] = [sol.sensitivity(parameter) for parameter in parameters]
    elif library == "torch":
        torch = pytest.importorskip("torch")
        jacobian = torch.autograd.functional.jacobian(
            lambda x: run(list(x)), torch.tensor(x, dtype=torch.float64)
        ).numpy()
    else:
        jax = pytest.importorskip("jax")
        with jax.enable_x64(True):
            jacobian = np.asarray(
                jax.jit(jax.jacfwd(lambda x: run(list(x))))(jax.numpy.array(x))
            )

    step = 1e-6
    differences = np.stack(
        [(run(x + step * e) - run(x - step * e)) / (2 * step) for e in np.eye(len(x))],
        axis=1,
    )
    assert jacobian == pytest.approx(differences, rel=1e-5, abs=1e-8)


def test_wing_in_a_slipstream():
    """
    A propeller's slipstream raises the lift of the wing behind it, and leaves that of the tip of the other side. In it,
    the swirl adds lift on one side of the propeller's axis and takes it away on the other. (Here, near static thrust,
    the raise of lift is about a quarter of that of `VortexLatticeMethod`, as the strips meet the field on their own,
    while a vortex lattice spreads it to its neighbors.)
    """
    airfoil = asb.Airfoil("naca0012")
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0.05 * y, y, 0], chord=0.3 - 0.1 * y, airfoil=airfoil)
            for y in np.linspace(0, 1, 11)
        ],
    )
    airplane = asb.Airplane(wings=[wing])
    op_point = asb.OperatingPoint(velocity=8, alpha_deg=4)
    propeller = asb.Propeller.from_diameter_and_pitch(
        diameter=0.3, pitch=0.2, xyz_c=[-0.15, 0.4, 0]
    )
    results = asb.BladeElementMomentum(
        propeller=propeller, op_point=op_point, rpm=6000
    ).run()
    slipstream = asb.PropellerSlipstream(propeller, op_point, results)

    without, aero = [
        asb.AeroBuildup(airplane, op_point, added_velocity=field).run()
        for field in (None, slipstream)
    ]
    assert aero["CL"] > 1.03 * without["CL"]
    lift, lift_without = [
        np.array([F[2] for F, _ in a["wing_aero_components"][0].sectional_loads])
        for a in (aero, without)
    ]
    y = np.array([xyz[1] for _, xyz in aero["wing_aero_components"][0].sectional_loads])
    in_stream = np.abs(y - 0.4) < 0.15
    assert np.sum(lift[in_stream]) > 1.2 * np.sum(lift_without[in_stream])
    assert np.max(lift[in_stream]) > 5 * np.max(lift_without[in_stream])  # Of the swirl
    assert lift[y < -0.6] == pytest.approx(lift_without[y < -0.6], rel=0.01)


def test_symmetric_wing_drawn_on_either_side_with_a_tail():
    """
    With a tail and a fin, whose strips meet the wing's wake, a symmetric wing still gives the same results drawn on the
    right or the left, from its root or from its tip, with the airplane's default references: the wake bridges the gap
    between the two roots, the ends nearer the plane of symmetry. (Before, a wing drawn on the left gave Cm -0.488
    instead of -0.313: its wake took the tip for the root.)
    """
    tail_airfoil = asb.Airfoil("naca0010")

    def run(side, order):
        tail = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec([4.0, 0, 0.5], 0.6, airfoil=tail_airfoil),
                asb.WingXSec([4.2, 1.2, 0.5], 0.4, airfoil=tail_airfoil),
            ],
        )
        fin = asb.Wing(
            xsecs=[
                asb.WingXSec([3.9, 0, 0], 0.7, airfoil=tail_airfoil),
                asb.WingXSec([4.2, 0, 1.0], 0.45, airfoil=tail_airfoil),
            ]
        )
        airplane = asb.Airplane(wings=[make_symmetric_wing(side, order), tail, fin], xyz_ref=[0.3, 0, 0])
        return asb.AeroBuildup(
            airplane, asb.OperatingPoint(velocity=25, alpha_deg=4, beta_deg=3, p=0.2, r=0.1)
        ).run_with_stability_derivatives()

    right = run(1, 1)
    keys = [key for key, value in right.items() if key[0] == "C" and np.size(value) == 1]
    assert len(keys) >= 6
    for side, order in [(-1, 1), (1, -1), (-1, -1)]:
        drawn = run(side, order)
        for key in keys:
            assert drawn[key] == pytest.approx(right[key], rel=1e-9, abs=1e-12), (side, order, key)


@pytest.mark.parametrize("library", ["torch", "jax"])
def test_wing_from_tip_to_tip_in_every_library(library, request):
    """A wing that crosses the plane of symmetry, of one airfoil: arrays of PyTorch and JAX, which a tree gives each
    cross-section its own copy of, give NumPy's results (before, they left one strip on both halves: CD +2.4%)."""
    pytest.importorskip(library)  # Before the objects are made, so that they are its trees
    airfoil = asb.Airfoil("naca2412")
    wing = asb.Wing(
        xsecs=[
            asb.WingXSec(xyz_le=[0.2, -3, 0], chord=0.5, airfoil=airfoil),
            asb.WingXSec(xyz_le=[0, 3, 0], chord=1.0, airfoil=airfoil, twist_deg=2.0),
        ]
    )
    analysis = asb.AeroBuildup(
        asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=20.0, alpha_deg=4.0, beta_deg=3.0)
    )
    expected = analysis.run()
    if library == "torch":
        torch = pytest.importorskip("torch")
        from torch.utils import _pytree as tree

        results = tree.tree_map(lambda x: torch.tensor(x, dtype=torch.float64), analysis).run()
    else:
        jax = pytest.importorskip("jax")
        before = jax.config.jax_enable_x64
        jax.config.update("jax_enable_x64", True)
        request.addfinalizer(lambda: jax.config.update("jax_enable_x64", before))
        leaves, structure = jax.tree.flatten(analysis)
        results = jax.tree.unflatten(structure, [jax.numpy.asarray(x) for x in leaves]).run()
    for k in ("CL", "CY", "Cl", "Cm", "Cn", "CD"):
        assert float(results[k]) == pytest.approx(float(expected[k]), rel=1e-12, abs=1e-15), k
