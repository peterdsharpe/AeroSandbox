import functools
import itertools
from typing import Any

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision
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
    assert np.shape(wing.strip_F_g) == np.shape(wing.strip_positions) == (len(wing._sectional_loads), 3)
    assert np.sum(wing.strip_F_g, axis=-2) == pytest.approx(wing.F_g)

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
        request.getfixturevalue("jax_with_double_precision")
        slope = gradient_of(Cm, jax.numpy.asarray(0.0))
    else:
        slope = np.get_value(gradient_of(Cm, asb.Opti().variable(init_guess=0.0)))
    assert float(slope) == pytest.approx(sum(differences) / 2, rel=1e-4)


@pytest.mark.parametrize("library", ["torch", "jax", "Opti"])
def test_box_of_three_wings_in_every_library(library, request):
    """
    A box wing drawn as three symmetric Wings, its height a tensor or a variable: NumPy's model, values and slope. Whether
    a root lies on the plane of symmetry, and whether any chain of wings joins, is decided from the values in every
    library. (Before, a root on the plane whose y was in an array of PyTorch, JAX or an `Opti` counted as off it: CL
    -2.2%, Cl of the other sign, and the slopes of another model.)
    """
    from aerosandbox.numpy._dispatch import gradient_of

    af = asb.Airfoil("naca0010")

    def CL(h):
        points = [[0, 0, 0], [0, 4, 0], [0, 4, h], [0, 0, h]]
        wings = [
            asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=list(a), chord=1.0, airfoil=af), asb.WingXSec(xyz_le=list(b), chord=1.0, airfoil=af)])
            for a, b in itertools.pairwise(points)
        ]
        return asb.AeroBuildup(
            asb.Airplane(wings=wings, xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8),
            asb.OperatingPoint(velocity=60, alpha_deg=4, beta_deg=2),
        ).run()["CL"]

    step = 1e-5
    expected, difference = CL(0.67), (CL(0.67 + step) - CL(0.67 - step)) / (2 * step)
    if library == "torch":
        torch = pytest.importorskip("torch")
        h = torch.tensor(0.67, dtype=torch.float64, requires_grad=True)
        value = CL(h)
        (slope,) = torch.autograd.grad(value, h)
    elif library == "jax":
        jax = pytest.importorskip("jax")
        request.getfixturevalue("jax_with_double_precision")
        value, slope = jax.value_and_grad(CL)(jax.numpy.asarray(0.67))  # One eager run: it compiles each operation
    else:
        opti = asb.Opti()
        h = opti.variable(init_guess=0.67)
        value, slope = opti.initial()(CL(h)), opti.initial()(gradient_of(CL, h))
    assert float(value) == pytest.approx(float(expected), rel=1e-12)
    assert float(slope) == pytest.approx(difference, rel=1e-4)


@pytest.mark.parametrize("layout", ["fin on a tail", "V of two Wings", "V of two Wings apart", "twin fins on a tail"])
def test_touching_wings_in_float32(layout):
    """
    PyTorch in float32, on the commonest layouts of wings that touch: float64's values to float32's precision, and finite
    slopes in the fins' height. The touching wings were m equal modes of `_modes_and_totals`, kept apart only by a
    regularization of 1e-9 of their size, which float32 (epsilon 1.2e-7) loses: its solve was singular. So was a V's wing
    alone in its block, in a plane neither horizontal nor vertical (its modes up and sideways one but for rounding), or
    3e-3 off where its roots are apart.
    """
    torch = pytest.importorskip("torch")
    af = asb.Airfoil("naca0010")

    def wing(points, chords, symmetric=False):
        return asb.Wing(symmetric=symmetric, xsecs=[asb.WingXSec(xyz_le=p, chord=c, airfoil=af) for p, c in zip(points, chords)])

    def airplane(h):
        if layout == "fin on a tail":
            wings = [
                wing([[0, 0, 0], [0.1, 4, 0.2]], [1.0, 0.6], symmetric=True),
                wing([[4, 0, 0.3], [4.2, 1.2, 0.3]], [0.5, 0.3], symmetric=True),
                wing([[4, 0, 0.3], [4.3, 0, 0.3 + h]], [0.5, 0.3]),
            ]
        elif layout.startswith("V of two Wings"):  # Both roots at y = 0, or 10% of a chord apart; 30 degrees from the vertical
            y = 0.025 if layout.endswith("apart") else 0.0
            wings = [wing([[0, side * y, 0], [0, side * (y + 0.577 * h), h]], [0.5, 0.5]) for side in (1, -1)]
        else:
            tail = wing([[0, 0, 0], [0, 1, 0]], [0.5, 0.5], symmetric=True)
            wings = [tail] + [wing([[0, y, 0], [0.15, y, h]], [0.5, 0.35]) for y in (0.4, 0.55)]
        return asb.Airplane(wings=wings, xyz_ref=[0.125, 0, 0], s_ref=1, c_ref=0.5, b_ref=2)

    keys = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
    results = {}
    for dtype in (torch.float32, torch.float64):
        h = torch.tensor(0.8, dtype=dtype, requires_grad=True)
        aero = asb.AeroBuildup(airplane(h), asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=3)).run()
        values = torch.stack([torch.as_tensor(aero[key]).reshape(()) for key in keys])
        assert values.dtype == dtype
        slopes = [torch.autograd.grad(value, h, retain_graph=True)[0] for value in values]
        results[dtype] = values.detach().double().numpy(), torch.stack(slopes).double().numpy()
    (values, slopes), (expected, expected_slopes) = results[torch.float32], results[torch.float64]
    assert np.all(np.isfinite(slopes))
    assert values == pytest.approx(expected, rel=1e-4, abs=1e-6)
    assert slopes == pytest.approx(expected_slopes, rel=1e-2, abs=1e-4)


def test_winglet_past_vertical_where_the_root_crosses_the_plane():
    """
    A winglet past vertical, a symmetric Wing given from the main wing's tip, joins it by a reversed chain, by the
    joint's weight: the same for a root at y = 0 and at 1e-9 m. (Before, only a root at exactly y = 0 counted: Cl jumped
    by 1.2e-3 there, about its whole change over +-4% c.)
    """
    af = asb.Airfoil("naca0010")

    def results(y0):
        cant = np.radians(150)
        wings = [
            asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y0, 0], chord=1.0, airfoil=af), asb.WingXSec(xyz_le=[0, 4, 0], chord=1.0, airfoil=af)]),
            asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 4, 0], chord=1.0, airfoil=af), asb.WingXSec(xyz_le=[0.5, 4 + np.cos(cant), np.sin(cant)], chord=0.5, airfoil=af)]),
        ]
        return asb.AeroBuildup(
            asb.Airplane(wings=wings, xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8),
            asb.OperatingPoint(velocity=40, alpha_deg=3, beta_deg=3),
        ).run()

    on, off = results(0.0), results(1e-9)
    for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        assert float(off[key]) == pytest.approx(float(on[key]), rel=1e-6, abs=1e-9), key


def test_winglet_past_vertical_on_a_wing_whose_root_lies_off_the_plane():
    """
    A winglet past vertical, as its own symmetric Wing, chains to a main wing whose root lies off the plane of symmetry
    (on a fuselage's side) as to one whose root joins across it: the airplane has the values of the same geometry drawn
    as one Wing. (Before, the chain needed the main root on the plane: CL fell 17% below the one Wing's, and Cl 39%.)
    """
    af = asb.Airfoil("naca0010")
    cant = np.radians(150)
    points, chords = [[0, 0.5, 0], [0, 4, 0], [0.5, 4 + np.cos(cant), np.sin(cant)]], [1.0, 1.0, 0.5]
    xsecs = lambda: [asb.WingXSec(xyz_le=p, chord=c, airfoil=af) for p, c in zip(points, chords)]

    def results(wings):
        return asb.AeroBuildup(
            asb.Airplane(wings=wings, xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8),
            asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=3),
        ).run()

    one = results([asb.Wing(symmetric=True, xsecs=xsecs())])
    two = results([asb.Wing(symmetric=True, xsecs=xsecs()[:2]), asb.Wing(symmetric=True, xsecs=xsecs()[1:])])
    assert float(two["CL"]) == pytest.approx(float(one["CL"]), rel=0.02)
    assert float(two["Cl"]) == pytest.approx(float(one["Cl"]), rel=0.1)


def test_joined_wing_whose_roots_both_lie_off_the_plane_is_finite_where_its_chain_turns():
    """
    A joined wing, front and rear wings tip to tip, both roots off the plane of symmetry: the chain starts at the root
    nearer the plane, by a weight between 1% and 2% of the chord. There, each orientation is a state of its own, blended
    (`WingStrips.pair_states`). (With the weight in the equations, the wing's own and the chain's aspect ratios were
    blended, the 3D factor became negative, and its power 0.2 gave NaN: rear root at y 0.4818-0.4837 and near 0.518.)
    """
    import math

    af = asb.Airfoil("naca0010")

    def results(y_rear):
        wings = [
            asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=p, chord=1.0, airfoil=af) for p in points])
            for points in ([[0, 0.5, 0], [0, 4, 0]], [[1.5, y_rear, 1.0], [0, 4, 0]])
        ]
        return asb.AeroBuildup(
            asb.Airplane(wings=wings, xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8),
            asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=3),
        ).run()

    ends = [float(results(y)["Cm"]) for y in (0.475, 0.495)]  # Each orientation's state alone
    for y in (0.4818, 0.4825, 0.4837, 0.5181):
        values = results(y)
        for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
            assert math.isfinite(float(values[key])), (y, key)
        if y < 0.49:  # Between the states that it blends
            assert min(ends) - 0.01 < float(values["Cm"]) < max(ends) + 0.01, y


@pytest.mark.parametrize("library", ["Opti", "torch", "jax.jit", "jax.jit at a reference"])
def test_joined_wing_where_its_chain_turns_is_one_result_in_every_library(library, request):
    """
    The joined wing above, in both bands of its chain's orientation: the same values in every library, and exact,
    finite derivatives. The orientation's states are blended also where its weight has no value (`jax.jit`); with the
    weight in the equations there, `jax.jit` gave NaN at 0.4825 where NumPy gave numbers. Under `jax.jit`, values
    only (each compilation takes long): without a reference, an error that names `np.hold_at()`; with one
    (`np.hold_at()`), of the reference's states, as NumPy's.
    """
    import numpy as onp

    af = asb.Airfoil("naca0010")
    keys = ("CL", "CD", "CY", "Cl", "Cm", "Cn")

    def results(y_rear):
        wings = [
            asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=p, chord=1.0, airfoil=af) for p in points])
            for points in ([[0, 0.5, 0], [0, 4, 0]], [[1.5, y_rear, 1.0], [0, 4, 0]])
        ]
        aero = asb.AeroBuildup(
            asb.Airplane(wings=wings, xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8),
            asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=3),
        ).run()
        return np.stack([np.reshape(aero[key], ()) for key in keys])

    if library.startswith("jax.jit"):
        jax = request.getfixturevalue("jax_with_double_precision")
        if library == "jax.jit":
            with pytest.raises(ValueError, match=r"np\.hold_at\(f, \*reference\)"):
                jax.jit(results)(jax.numpy.asarray(0.4825))
            return
        # In the first band, where the reference takes two of the three states
        values = [jax.jit(np.hold_at(results, 0.4825))(jax.numpy.asarray(0.4825))]
        for y, value in zip((0.4825, 0.5181), values):
            assert onp.asarray(value) == pytest.approx(onp.asarray(results(y), dtype=float), rel=1e-10, abs=1e-12), y
        return
    elif library == "torch":
        torch = pytest.importorskip("torch")
        of = lambda y: [
            x.detach().numpy() for x in torch.func.jvp(results, (torch.tensor(y, dtype=torch.float64),), (torch.tensor(1.0, dtype=torch.float64),))
        ]
    else:
        from aerosandbox.numpy._dispatch import jacobian_of

        def of(y):
            opti = asb.Opti()
            x = opti.variable(init_guess=y)
            sol = opti.initial()
            return [onp.ravel(onp.asarray(sol(z), dtype=float)) for z in (results(x), jacobian_of(results, x))]

    h = 1e-7
    for y in (0.4825, 0.5181):
        expected = onp.asarray(results(y), dtype=float)
        slope = (onp.asarray(results(y + h), dtype=float) - onp.asarray(results(y - h), dtype=float)) / (2 * h)
        value, derivative = of(y)
        assert onp.all(onp.isfinite(value)) and onp.all(onp.isfinite(derivative)), y
        assert value == pytest.approx(expected, rel=1e-10, abs=1e-12), y
        assert derivative == pytest.approx(slope, rel=1e-4, abs=1e-6 * onp.max(onp.abs(slope))), y


@pytest.mark.parametrize("layout", ["wing alone", "wing and tail", "V of two Wings"])
def test_jax_jit_without_a_reference_raises_and_with_one_gives_numpys_results(layout, request):
    """
    Under `jax.jit()`, the geometry has no values, so AeroBuildup can't decide its structure (which way a wing runs,
    which wings join or pair): it raises a `ValueError` that names `np.hold_at()` at the first such choice, also for a
    wing alone. (It warned, and with several Wings gave other numbers than NumPy: a V of two Wings by up to 8.7 times a
    coefficient.) With `np.hold_at()`, the structure is decided at the reference and held: NumPy's results, to rounding.
    """
    import numpy as onp

    jax = request.getfixturevalue("jax_with_double_precision")
    af = asb.Airfoil("naca0010")
    keys = ("CL", "CD", "CY", "Cl", "Cm", "Cn")

    def make_wing(points, chords, symmetric=False):
        return asb.Wing(symmetric=symmetric, xsecs=[asb.WingXSec(xyz_le=p, chord=c, airfoil=af) for p, c in zip(points, chords)])

    def results(s):
        if layout == "V of two Wings":  # Two fins at 30 degrees from the vertical, their roots s apart
            t = onp.tan(onp.radians(30))
            wings = [make_wing([[0, side * s / 2, 0], [0, side * (s / 2 + t), 1]], [0.5, 0.5]) for side in (1, -1)]
        else:  # Of semispan s
            wings = [make_wing([[0, 0, 0], [0.1, s, 0.1]], [0.6, 0.4], symmetric=True)]
            if layout == "wing and tail":
                wings.append(make_wing([[2, 0, 0.2], [2, 0.8, 0.2]], [0.4, 0.4], symmetric=True))
        aero = asb.AeroBuildup(
            asb.Airplane(wings=wings, xyz_ref=[0.125, 0, 0], s_ref=1, c_ref=0.5, b_ref=2),
            asb.OperatingPoint(velocity=40, alpha_deg=4, beta_deg=3),
        ).run()
        return np.stack([np.reshape(aero[key], ()) for key in keys])

    s = 0.0 if layout == "V of two Wings" else 2.0
    with pytest.raises(ValueError, match=r"np\.hold_at\(f, \*reference\)"):
        jax.jit(results)(jax.numpy.asarray(s))
    if layout != "wing alone":
        value = jax.jit(np.hold_at(results, s))(jax.numpy.asarray(s))
        assert onp.asarray(value) == pytest.approx(onp.asarray(results(s), dtype=float), rel=1e-10, abs=1e-12)


def test_jax_jit_with_a_reference_holds_the_far_form_as_an_opti_does(request):
    """
    The form of the plate field between a strip and a far plate (`trefftz_wake._far_pairs`) is a structure held at the
    reference, with a margin: exact where the pair moves to half or twice its distance. Under `jax.jit(np.hold_at(f,
    *reference))` it had no margin (exact only at the reference): a tail with a fin, held at x 1.5 and called at 0.8, was
    1.2e-11 off NumPy, at 0.65 9.7e-11 (referee36 M1). It takes the margin as the `Opti` built at the same reference does:
    both give NumPy's results there.
    """
    import warnings

    import numpy as onp

    jax = request.getfixturevalue("jax_with_double_precision")
    af = asb.Airfoil("naca0010")
    keys = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
    op_point = asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=3, p=0.05, q=0.02, r=0.03)

    def make_wing(points, chords, symmetric=True):
        return asb.Wing(symmetric=symmetric, xsecs=[asb.WingXSec(xyz_le=p, chord=c, airfoil=af) for p, c in zip(points, chords)])

    def results(x):  # A wing, and a tail with a fin on it, the tail's leading edge at x
        wings = [
            make_wing([[0, 0, 0], [0.05, 2, 0.05]], [0.5, 0.4]),
            make_wing([[x, 0, 0.1], [x + 0.05, 0.7, 0.1]], [0.3, 0.25]),
            make_wing([[x, 0, 0.1], [x + 0.1, 0, 0.5]], [0.3, 0.2], symmetric=False),
        ]
        aero = asb.AeroBuildup(asb.Airplane(wings=wings, xyz_ref=[0.2, 0, 0], s_ref=1.8, c_ref=0.45, b_ref=4), op_point).run()
        return np.stack([np.reshape(aero[key], ()) for key in keys])

    held = jax.jit(np.hold_at(results, 1.5))
    for x in (0.8, 0.65):
        opti = asb.Opti()
        variable = opti.variable(init_guess=1.5)
        opti.subject_to(variable == x)
        of_opti = results(variable)
        with warnings.catch_warnings():  # (The Opti may warn that a held structure differs at the solution: conservative)
            warnings.simplefilter("ignore")
            sol = opti.solve(verbose=False)
        at = float(sol(variable))  # (x to the solver's tolerance)
        expected = onp.asarray(results(at), dtype=float)
        assert onp.asarray(sol(of_opti), dtype=float) == pytest.approx(expected, rel=1e-12, abs=1e-14)
        assert onp.asarray(held(jax.numpy.asarray(at))) == pytest.approx(expected, rel=1e-12, abs=1e-14), x


def _tip_fins(sweep, washout, root_chord, tip_chord, cant=0.0, fin_chord=None, station=0.0, height=0.11):
    """A swept, twisted flying wing of semispan 0.6 with fins on its tips, their roots at the tip's leading edge: the twist
    lowers the tip's quarter chord under the fin's root, so the weight of their chain, and the fin's root sheet, move."""
    af = asb.Airfoil("naca0010")
    f = [0.0, 0.2, 0.45, 0.7, 0.95, 1.0]
    wing = asb.Wing(name="Wing", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[s * 0.6 * np.tand(sweep), s * 0.6, 0], chord=root_chord + s * (tip_chord - root_chord), twist_deg=-washout * s, airfoil=af)
        for s in f
    ])
    x = 0.6 * np.tand(sweep) + station * tip_chord
    fins = asb.Wing(name="Fins", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[x, 0.6, 0], chord=tip_chord if fin_chord is None else fin_chord, airfoil=af),
        asb.WingXSec(xyz_le=[x + 0.07, 0.6 + height * np.sind(cant), height * np.cosd(cant)], chord=0.08, airfoil=af),
    ])
    return asb.Airplane(wings=[wing, fins], xyz_ref=[0.1, 0, 0], s_ref=0.3, c_ref=0.27, b_ref=1.2)


def _two_fins(s):
    """A wing, and a symmetric fin behind it at y = s: the fin and its mirror image 2 s apart"""
    af = asb.Airfoil("naca0010")
    wing = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=p, chord=c, airfoil=af) for p, c in [([0, 0, 0], 0.3), ([0.05, 1.0, 0.05], 0.2)]])
    fins = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=p, chord=c, airfoil=af) for p, c in [([1.0, s, 0], 0.15), ([1.1, s, 0.3], 0.1)]])
    return asb.Airplane(wings=[wing, fins], xyz_ref=[0.1, 0, 0], s_ref=0.5, c_ref=0.25, b_ref=2)


def _two_tails(z):
    """A wing, a tail, and a second tail z above it"""
    af = asb.Airfoil("naca0010")
    surfaces = [([0, 0, 0], [0.05, 1.0, 0.05], 0.3, 0.2), ([1.0, 0, 0.1], [1.05, 0.35, 0.1], 0.15, 0.1), ([1.2, 0, 0.1 + z], [1.25, 0.3, 0.1 + z], 0.12, 0.1)]
    return asb.Airplane(
        wings=[asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=a, chord=c, airfoil=af), asb.WingXSec(xyz_le=b, chord=d, airfoil=af)]) for a, b, c, d in surfaces],
        xyz_ref=[0.1, 0, 0], s_ref=0.5, c_ref=0.25, b_ref=2,
    )


_DESIGN_AT_START, _DESIGN_AT_SOLUTION = dict(sweep=15.05, washout=2.48, root_chord=0.3328, tip_chord=0.2019), dict(sweep=21.85, washout=4.325, root_chord=0.3496, tip_chord=0.1503)


@pytest.mark.parametrize(
    "make, start, solution",
    [
        pytest.param(_tip_fins, {**_DESIGN_AT_START, "cant": 0.0, "fin_chord": 0.2, "station": 0.0}, {**_DESIGN_AT_SOLUTION, "cant": 20.0, "fin_chord": 0.12, "station": 0.1}, id="tip fins"),
        pytest.param(_tip_fins, {**_DESIGN_AT_START, "height": 0.003}, {**_DESIGN_AT_SOLUTION, "height": 0.11}, id="winglet that grows"),
        pytest.param(_two_fins, {"s": 3.0}, {"s": 0.05}, id="two fins that approach"),
        pytest.param(_two_tails, {"z": 2.0}, {"z": 0.03}, id="two tails that approach"),
    ],
)
def test_optimization_that_brings_far_sheets_close_gives_the_results_with_numbers(make, start, solution):
    """
    In an optimization whose solution brings pairs of the wake's sheets close that are far apart at its initial guess,
    the results at the solution are those with numbers there. Pairs far apart at the initial guess took the series of
    `trefftz_wake._mean_ln_between_sheets` alone, held, where it diverges at the solution: the tip fins' CD was 0.49 off
    (the twist moved the fin's root sheet, whose length grew 18 times), the fins that approach 0.17 off, the tails 2.4e-7.
    Now every pair takes the blend, which is the series where that is all of it: the same as with numbers, bit for bit.
    """
    import warnings

    import numpy as onp

    keys = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
    op_point = asb.OperatingPoint(velocity=10, alpha_deg=3, beta_deg=2)
    opti = asb.Opti()
    variables = {k: opti.variable(init_guess=v) for k, v in start.items()}
    opti.subject_to([variables[k] == solution[k] for k in variables])
    aero = asb.AeroBuildup(make(**variables), op_point).run()
    with warnings.catch_warnings():  # (The Opti may warn that another held structure differs at the solution: conservative)
        warnings.simplefilter("ignore")
        sol = opti.solve(verbose=False)
    numbers = asb.AeroBuildup(make(**{k: float(sol(v)) for k, v in variables.items()}), op_point).run()
    expected = onp.array([float(numbers[k]) for k in keys])
    assert onp.array([float(sol(aero[k])) for k in keys]) == pytest.approx(expected, rel=1e-8, abs=1e-9)


def make_c_wing_at_a_pole(h):
    """A C-wing whose upper part, of twice the chord, lies h above its tip: its lifting line has a pole near h = 8e-4."""
    points = [[0, 0, 0], [0, 3.99, 0.05 * 3.99 / 4], [0, 4, 0.05], [0, 4, 0.05 + h], [0, 2, 0.05 + h]]
    wing = asb.Wing(
        name="C-wing", symmetric=True,
        xsecs=[asb.WingXSec(xyz_le=p, chord=c, airfoil=asb.Airfoil("naca0010")) for p, c in zip(points, [1, 1, 1, 2, 2])],
    )
    return asb.Airplane(wings=[wing], xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8)


def test_impossible_wake_warns_with_numbers_and_at_the_solution_of_an_opti():
    """
    Where wings fold back close to themselves, AeroBuildup's lifting line has poles: finite, absurd lift and drag. The
    induced drag of a group of wings from their own wake alone, the energy that it leaves behind, can't be below zero, so
    `run()` warns where it is, naming the wings (`trefftz_wake._impossible_wakes`); an `Opti` warns after a solve that ends
    there, and `validity_report()` says so, with nothing added to what the solver computes.
    """
    from aerosandbox.aerodynamics.aero_3D import aero_buildup

    op_point = asb.OperatingPoint(velocity=60, alpha_deg=4, beta_deg=2)
    with pytest.warns(UserWarning, match=r"AeroBuildup's wake is impossible: at the wings C-wing, their induced drag is below zero"):
        aero = asb.AeroBuildup(make_c_wing_at_a_pole(8e-4), op_point).run()
    assert aero["D_induced"] < 0

    def build(check=aero_buildup.check_at_solution):
        opti = asb.Opti()
        h = opti.variable(init_guess=1e-3)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(aero_buildup, "check_at_solution", check)
            CL = asb.AeroBuildup(make_c_wing_at_a_pole(h), op_point).run()["CL"]
        opti.subject_to(h == 8e-4)
        opti.minimize(CL**2)
        return opti, CL

    opti, CL = build()
    sizes = [cas.Function("f", cas.symvar(x), [x]).n_nodes() for x in (opti.casadi(CL), opti.casadi(build(lambda *_: None)[1]))]
    assert sizes[0] == sizes[1]  # The check adds nothing to the graph
    with pytest.warns(UserWarning, match=r"At the solution: AeroBuildup's wake is impossible: at the wings C-wing") as record:
        sol = opti.solve(verbose=False)
    (message,) = [str(w.message) for w in record if "wake is impossible" in str(w.message)]
    assert sol.validity_report()["wrong"] == [message.removeprefix("At the solution: ")]


def test_ordinary_airplanes_have_possible_wakes():
    """
    The check of `test_impossible_wake_warns_with_numbers_and_at_the_solution_of_an_opti` gives no false alarm on
    ordinary airplanes, in sideslip and rotation, at negative lift, and on two wings in formation, a small one in the
    upwash of the other: the check is of the drag of each group of wings from their own wake, which can't be negative,
    not of each wing's drag with the other's wash in it, which can.
    """
    import warnings

    airfoil = asb.Airfoil("naca0010")
    wing = lambda points, chord: asb.Wing(xsecs=[asb.WingXSec(xyz_le=p, chord=chord, airfoil=airfoil) for p in points])
    formation = asb.Airplane(  # A small wing just outboard of a large one's tip, in its upwash
        wings=[wing([[0, -4, 0], [0, 4, 0]], 1), wing([[2, 4.1, 0], [2, 5.1, 0]], 0.3)], xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8
    )
    op_points = [
        asb.OperatingPoint(velocity=60, alpha_deg=4, beta_deg=5),
        asb.OperatingPoint(velocity=30, alpha_deg=-6, beta_deg=-2, p=0.4, q=0.2, r=0.3),
    ]
    for airplane in (make_whole_airplane(), make_airplane_with_control_surfaces(aileron=5, elevator=-3), formation):
        for op_point in op_points:
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message="AeroBuildup's wake is impossible")
                asb.AeroBuildup(airplane, op_point).run()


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


def test_symmetric_wing_drawn_any_way():
    """
    A symmetric wing gives the same results drawn from its root or from its tip, on the right side or on the left. Its
    root is the end nearer the plane of symmetry, and the gap there counts with its sign (Peter Sharpe's rule,
    2026-12-27: by the root's y), so halves that overlap are no gap: with |y|, the side force of a V folded where its
    root crosses the plane. (Taking the end that `Wing._span_sign()` names as the root, as `Wing._root_y()` does, gives
    the tip of a wing drawn on the left from its root, which changed Cm by 1.1% here.)
    """
    airfoil = asb.Airfoil("naca0012")

    def run(root_y=0.1, side=1, order=1, dihedral=0, **op_point):
        tip = [0.2, root_y + 4 * np.cosd(dihedral), 4 * np.sind(dihedral)]
        xsecs = [
            asb.WingXSec(xyz_le=[x, side * y, z], chord=chord, airfoil=airfoil)
            for (x, y, z), chord in [([0, root_y, 0], 1.0), (tip, 0.5)]
        ]
        return asb.AeroBuildup(
            asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=xsecs[::order])]),
            asb.OperatingPoint(velocity=20, **op_point),
        ).run()

    right = run(alpha_deg=4)
    for side, order in [(1, -1), (-1, 1), (-1, -1)]:
        drawn = run(side=side, order=order, alpha_deg=4)
        for key in ("CL", "CD", "Cm"):
            assert drawn[key] == pytest.approx(right[key], rel=1e-9), (side, order, key)

    CY = [run(root_y, dihedral=40, beta_deg=4)["CY"] for root_y in (-0.05, 0, 0.05)]
    assert np.sign(CY[1] - CY[0]) == np.sign(CY[2] - CY[1])


def test_symmetric_wing_drawn_any_way_with_a_tail_and_a_fin():
    """
    A symmetric wing with dihedral, twist, camber and a flap, behind which are a tail and a fin, gives the same six
    coefficients drawn from its root or from its tip, on the right side or on the left, in sideslip and in roll and yaw
    rates: the wake joins the same halves, and the tail and the fin see the same downwash and sidewash. The reference
    lengths are the defaults, the wing's own (`Wing.area()`, `mean_aerodynamic_chord()`, `span()`), so that they are
    checked to be the same for every drawing too.
    """
    wing_airfoil, tail_airfoil = asb.Airfoil("naca2412"), asb.Airfoil("naca0010")

    def run(side, order):
        points = [([0, 0.1, 0], 1.0, 2), ([0.15, 2.0, 0.15], 0.8, 0), ([0.3, 4.0, 0.4], 0.5, -2)]
        xsecs = [
            asb.WingXSec(xyz_le=[x, side * y, z], chord=chord, twist_deg=twist, airfoil=wing_airfoil)
            for (x, y, z), chord, twist in points
        ]
        # A control surface belongs to the cross-section where its section starts
        xsecs[0 if order == 1 else 1].control_surfaces = [asb.ControlSurface(deflection_deg=5)]
        tail = [asb.WingXSec(xyz_le=xyz, chord=chord, airfoil=tail_airfoil) for xyz, chord in [([4, 0, 0.5], 0.6), ([4.2, 1.2, 0.5], 0.4)]]
        fin = [asb.WingXSec(xyz_le=xyz, chord=chord, airfoil=tail_airfoil) for xyz, chord in [([3.9, 0, 0], 0.7), ([4.2, 0, 1.0], 0.45)]]
        return asb.AeroBuildup(
            asb.Airplane(
                wings=[asb.Wing(symmetric=True, xsecs=xsecs[::order]), asb.Wing(symmetric=True, xsecs=tail), asb.Wing(xsecs=fin)],
                xyz_ref=[0.3, 0, 0],
            ),
            asb.OperatingPoint(velocity=25, alpha_deg=4, beta_deg=3, p=0.2, r=0.1),
        ).run()  # fmt: skip

    right = run(1, 1)
    for side, order in [(1, -1), (-1, 1), (-1, -1)]:
        drawn = run(side, order)
        for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
            assert drawn[key] == pytest.approx(right[key], rel=1e-9), (side, order, key)


def test_symmetric_wing_whose_halves_overlap_at_the_root():
    """
    A V whose halves overlap at the root by d = 3% of the chord acts as one wing, as halves that overlap are no gap
    (Peter Sharpe's rule, 2026-12-27: by the root's y, signed). So its CL and Clp are those of the same halves with their
    root on the plane, within the overlap's own geometric effect: the overlap shortens the span b by 2 d, so CL moves
    by less than 2 d / b, and the arms of the roll damping shrink by d' = d cos(dihedral), so strip theory's Clp falls
    by 1 - ((L - d')^3 + d'^3) / L^3 (L the length of a half), within 2 d / b. With the junction weights of the wake by
    y^2, the overlap was a gap, which fades the bridge between a V's roots: CL +1.9%.
    """
    airfoil, dihedral, L, d = asb.Airfoil("naca0012"), 40, 4.0, 0.03

    def run(root_y, side=1, order=1):
        points = [[0, root_y, 0], [0, root_y + L * np.cosd(dihedral), L * np.sind(dihedral)]]
        xsecs = [asb.WingXSec(xyz_le=[x, side * y, z], chord=1, airfoil=airfoil) for x, y, z in points]
        return asb.AeroBuildup(
            asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=xsecs[::order])], s_ref=2 * L, c_ref=1, b_ref=2 * L),
            asb.OperatingPoint(velocity=30, alpha_deg=4),
        ).run_with_stability_derivatives(alpha=False, beta=False, p=True, q=False, r=False)

    on_plane = run(0)
    share = 2 * d / (2 * L * np.cosd(dihedral))
    arm = d * np.cosd(dihedral)
    for side, order in [(1, 1), (-1, -1)]:
        overlap = run(-d, side, order)
        assert overlap["CL"] == pytest.approx(on_plane["CL"], rel=share)
        assert overlap["Clp"] == pytest.approx(on_plane["Clp"] * ((L - arm) ** 3 + arm**3) / L**3, rel=share)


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


def test_part_span_flap_at_low_reynolds_number():
    """
    The lift of a flap on the outer half of a wing (aspect ratio 8, NACA 2412, Re 2.6e5) against a converged
    `LiftingLine` with the same sections: 0.91 of it, as 0.92 with sections of slope 2 pi, where a vortex lattice is
    0.92 of the lifting line too. Where only the linear load shed the wake, it gave 0.85: laminar separation bends the
    deflected airfoil's lift curve near alpha = 0.
    """
    xsecs = [
        asb.WingXSec(
            xyz_le=[0, y, 0],
            chord=0.25,
            airfoil=asb.Airfoil("naca2412"),
            control_surfaces=[asb.ControlSurface(name="Flap", hinge_point=0.75)] if y == 0.5 else [],
        )
        for y in (0, 0.5, 1)
    ]
    airplane = asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=xsecs)])

    def lift_per_degree(analysis, **kwargs):
        CL = [
            analysis(
                airplane.with_control_deflections(deflections_deg={"Flap": deflection}),
                asb.OperatingPoint(velocity=15, alpha_deg=3),
                model_size="medium",
                **kwargs,
            ).run()["CL"]
            for deflection in (0, 5)
        ]
        return (CL[1] - CL[0]) / 5

    ratio = lift_per_degree(asb.AeroBuildup) / lift_per_degree(asb.LiftingLine, spanwise_resolution=16)
    assert 0.88 < ratio < 0.95


def test_flying_wing_trims_near_the_stall():
    """
    The flying wing of the skill example (MH60, Re about 1.5e5 to 2.5e5) trims at 1.3 times its stall speed with its
    elevons: 13 degrees up, where `LiftingLine` takes 18 (4.6: 9). Where only the linear load shed the wake,
    deflections of up to 30 degrees could not balance it.
    """
    xsecs = []
    for fraction in (0, 0.2, 0.4, 0.6, 0.8, 1):
        xsecs.append(
            asb.WingXSec(
                xyz_le=[0.7 * fraction * np.tand(25), 0.7 * fraction, 0],
                chord=0.3 - 0.12 * fraction,
                twist_deg=-2 * fraction,
                airfoil=asb.Airfoil("mh60"),
                control_surfaces=[asb.ControlSurface(name="Elevon", hinge_point=0.75)] if fraction >= 0.4 else [],
            )
        )
    trim = asb.Trim(
        airplane=asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=xsecs)]),
        op_point=asb.OperatingPoint(velocity=9.0),
        mass_props=asb.MassProperties(mass=1.1, x_cg=0.176),
        controls=["Elevon"],
        analysis=functools.partial(asb.AeroBuildup, model_size="medium"),
    )
    assert -16 < trim.deflections_deg["Elevon"] < -10


def test_elevator_of_a_small_tail():
    """
    The elevator of a NACA 0012 tail at Re 1.2e5, behind a wing: its pitching moment per degree is 0.61 of a converged
    `LiftingLine`'s with the same sections (4.6: 0.44). Where only the linear load shed the wake, it was 0.20, and with
    the flap's lift taken over +-5 degrees, -0.23: the wrong way.
    """
    naca2412, naca0012 = asb.Airfoil("naca2412"), asb.Airfoil("naca0012")
    wing = asb.Wing(
        symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=0.25, airfoil=naca2412) for y in (0, 1)]
    )
    elevator = asb.ControlSurface(name="Elevator", hinge_point=0.75)
    tail = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=0.12, airfoil=naca0012, control_surfaces=[elevator]),
            asb.WingXSec(xyz_le=[0, 0.3, 0], chord=0.12, airfoil=naca0012),
        ],
    ).translate([0.9, 0, 0])
    airplane = asb.Airplane(wings=[wing, tail])

    def moment_per_degree(analysis, **kwargs):
        Cm = [
            analysis(
                airplane.with_control_deflections(deflections_deg={"Elevator": deflection}),
                asb.OperatingPoint(velocity=15, alpha_deg=3),
                xyz_ref=[0.08, 0, 0],
                model_size="medium",
                **kwargs,
            ).run()["Cm"]
            for deflection in (0, 5)
        ]
        return (Cm[1] - Cm[0]) / 5

    ratio = moment_per_degree(asb.AeroBuildup) / moment_per_degree(asb.LiftingLine, spanwise_resolution=16)
    assert 0.45 < ratio < 0.8


def test_lift_past_the_stall():
    """
    A rectangular NACA 2412 wing of aspect ratio 8 at Re 2.6e5 and 45 degrees, far past the stall: 1.14 times the lift
    of `NonlinearLiftingLine` (0.99). Where the strips answered the downwash of the lift that the stalled ones lose with
    the lift slope of attached flow, it was 1.57 times.
    """
    wing = asb.Wing(
        symmetric=True,
        xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=0.25, airfoil=asb.Airfoil("naca2412")) for y in (0, 1)],
    )
    airplane = asb.Airplane(wings=[wing])
    op_point = asb.OperatingPoint(velocity=15, alpha_deg=45)
    CL = asb.AeroBuildup(airplane, op_point, model_size="medium").run()["CL"]
    expected = asb.NonlinearLiftingLine(airplane, op_point, spanwise_resolution=16).run()["CL"]
    assert CL == pytest.approx(expected, rel=0.2)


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
    n_strips = len(wing._sectional_loads)
    assert np.shape(wing.strip_positions) == (n_strips, 3)
    assert np.shape(wing.strip_analysis_confidences) == (n_strips,)
    lowest = min(wing.strip_analysis_confidences)
    with pytest.raises(AttributeError, match="is now `strip_analysis_confidences`"):
        wing.sectional_analysis_confidences  # A list in version 4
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
    assert np.shape(wing.strip_analysis_confidences) == (len(rates), n_strips)
    lowest = np.min(wing.strip_analysis_confidences, axis=-1)
    assert np.all((lowest - 0.01 <= values) & (values <= lowest + 1e-12))
    assert values == pytest.approx(aero["analysis_confidence"], rel=1e-12)
    assert slopes[0] * slopes[-1] < 0  # The side that is lowest changes
    assert slopes[2:4] == pytest.approx([0, 0], abs=1e-6 * abs(slopes[0]))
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
    state: dict[str, Any] = {"velocity": np.array([100.0, 270.0]), "alpha_deg": np.array([2.0, 2.0])}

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
    state: dict[str, Any] = dict(velocity=20.0, alpha_deg=4.0, beta_deg=3.0, p=0.1, q=0.2, r=-0.1)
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
        tail_chord = opti.variable(init_guess=0.3, lower=0.05)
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


@pytest.mark.parametrize(
    "washout, alpha_deg, vlm",
    [(True, 4, 0.5181), (True, 6, 0.5766), (False, 4, 0.7055)],
)
def test_span_efficiency_of_a_wing_with_a_narrow_waist_and_washout(washout, alpha_deg, vlm):
    """
    Compares e = CL^2 / (pi AR CDi) with a converged vortex lattice, on the planform of an optimized glider wing
    (Feather, 2026-12-27): its chords narrow from 32 cm at the root to 2 cm at 80% of the half span, then widen to 4 cm at
    the tip, with 6.6 deg of washout. The sections' lift is exactly 2 pi (alpha - alpha_0), alpha_0 by thin-airfoil theory
    of the camber line that the vortex lattice takes, so both have the same section. A span efficiency of aspect ratio,
    taper and sweep alone (Nita and Scholz) gives 0.86 for both wings, as AeroBuildup did before its loads took their
    spanwise shape. The vortex lattice's e moves by under 0.05% from 24 x 12 to 40 x 16 panels per section (the
    values here); AeroBuildup is within 4% of it here, at lifts of 0.38 to 0.55. At alpha = 2 deg (CL 0.21), where the
    washout's own drag is most of the induced drag, it is 6.5% above (0.4168 against 0.3914).
    """

    class LinearAirfoil(asb.Airfoil):
        def get_aero_from_neuralfoil(self, *, alpha_deg, **kwargs):
            theta = np.linspace(0, np.pi, 4001)
            z = self.local_camber(x_over_c=(1 - np.cos(theta)) / 2)
            slope = np.gradient(z, theta)[1:-1] / (np.sin(theta[1:-1]) / 2)  # dz/dx
            alpha_0 = -np.trapezoid(slope * (np.cos(theta[1:-1]) - 1), theta[1:-1]) / np.pi
            CL = 2 * np.pi * (np.radians(alpha_deg) - alpha_0)
            return {"CL": CL, "CD": 0 * CL, "CM": 0 * CL}

    # Half-span position along the 10 deg dihedral [m], chord [m] and twist [deg] at the planform's breaks
    stations = [(0, 0.321, 0), (0.301, 0.229, -1.3), (0.573, 0.113, -3.07), (0.788, 0.021, -5.33), (0.926, 0.018, -6.57), (0.974, 0.038, -6.29)]
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[0.25 * (0.321 - chord), s * np.cosd(10), s * np.sind(10)],
                chord=chord,
                twist_deg=twist if washout else 0,
                airfoil=LinearAirfoil("naca2412"),
            )
            for s, chord, twist in stations
        ],
    )  # fmt: skip
    airplane = asb.Airplane(wings=[wing])
    op_point = asb.OperatingPoint(velocity=10, alpha_deg=alpha_deg)
    aero = asb.AeroBuildup(airplane, op_point).run()
    CDi = aero["D_induced"] / op_point.dynamic_pressure() / airplane.s_ref
    e = aero["CL"] ** 2 / (np.pi * wing.aspect_ratio() * CDi)
    assert e == pytest.approx(vlm, rel=0.05)


def test_optimal_taper():
    """
    Finds the chords with the least drag at the same lift, span and area, from equal chords. Hoerner gives a taper ratio
    of 0.45 for the least induced drag. The model for the span efficiency must not lead to a wing with a wider tip.
    """
    opti = asb.Opti()
    root_chord = opti.variable(init_guess=1, lower=0.1)
    tip_chord = opti.variable(init_guess=1, lower=0.1)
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


def test_root_of_a_turned_wing_with_variables():
    """
    A symmetric wing that a frame turned about z has the quarter chord of its root at y = c sin(angle) / 4, where the
    root starts to be an end that a fin there joins. Numbers and variables must give the same results at the same angle.
    """

    def run(angle):
        airfoil = asb.Airfoil("naca0012")
        wing = asb.Wing(
            symmetric=True,
            frame=asb.Frame([0, 0, 0], axis="z", angle_deg=angle),
            xsecs=[
                asb.WingXSec(xyz_le=point, chord=chord, airfoil=airfoil)
                for point, chord in [([0, 0, 0], 1), ([0.6, 3, 0], 0.5)]
            ],
        )
        fin = asb.Wing(
            xsecs=[
                asb.WingXSec(xyz_le=point, chord=chord, airfoil=airfoil)
                for point, chord in [([0, 0, 0], 1), ([0.6, 0, 1], 0.5)]
            ]
        )
        aero = asb.AeroBuildup(
            asb.Airplane(parts=[wing, fin], s_ref=4, c_ref=0.8, b_ref=6),
            asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=5),
        ).run()
        return [aero[key] for key in ("CL", "CY", "Cl", "Cn")]

    angle = 2.29  # sin(angle) / 4 = 0.9993% of the root chord, just inside the 1% where the root is no end
    x = cas.MX.sym("x")
    function = cas.Function("run", [x], [cas.vertcat(*run(x))])
    assert function(angle).full()[:, 0] == pytest.approx(np.array(run(angle)), rel=1e-9)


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
        (4, 0, 0.4581),
        (4, 0.5, 0.4719),
        (4, 1.5, 0.5180),
        (-3, 0, -0.5517),
        (-3, 0.3, -0.5465),
    ],
)
def test_neutral_point_with_a_tail_or_a_canard(x_tail, z_tail, avl):
    """
    Compares x_np with AVL 3.40 (`cl_alpha_factor=1`), at alpha = 3 deg, converged: 32 x 8, 64 x 12 and 96 x 8 cosine
    spaced panels per half wing agree within 3e-4 chords. (The earlier pins, from 32 or 24 by 8 uniformly spaced panels,
    were 0.004 to 0.006 chords farther from the wing.) With AVL's vortex core off, the tails at z 0.5 and 1.5 and the canard at
    0.3 move by at most 0.002; in the plane of the wing, core-off AVL does not converge (the tail: 0.454, 0.450, 0.469
    over the three meshes; the canard breaks down). AeroBuildup is within 0.04 chords. Without the flow that the wings
    induce on each other, it is off by 0.16 with the first tail.
    """
    aero = asb.AeroBuildup(
        make_wing_and_tail(x_tail, z_tail), asb.OperatingPoint(velocity=50, alpha_deg=3)
    ).run_with_stability_derivatives(beta=False, p=False, q=False, r=False)
    assert aero["x_np"] == pytest.approx(avl, abs=0.04)


@functools.cache
def _x_np_of_canard_and_wing_in_sections(n: int) -> float:
    """x_np of the canard and wing of `test_neutral_point_with_a_tail_or_a_canard`, with the wing drawn in n sections per
    side (for `test_canard_wash_on_a_wing_drawn_in_sections`)."""

    def make_wing(x, half_span, chord, n):
        return asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=[x - 0.25 * chord, y, 0], chord=chord, airfoil=asb.Airfoil("naca0012"))
                for y in np.linspace(0, half_span, n + 1)
            ],
        )

    return float(
        asb.AeroBuildup(
            asb.Airplane(wings=[make_wing(0, 4, 1, n), make_wing(-3, 1.5, 0.6, 1)], s_ref=8, c_ref=1, b_ref=8, xyz_ref=[0, 0, 0]),
            asb.OperatingPoint(velocity=50, alpha_deg=3),
        ).run_with_stability_derivatives(beta=False, p=False, q=False, r=False)["x_np"]
    )


def test_canard_wash_on_a_wing_drawn_in_sections():
    """
    The canard of `test_neutral_point_with_a_tail_or_a_canard`, whose tip vortices cross the wing behind it, with the
    same wing drawn in 1, 2, 4 and 8 sections per side, against converged AVL as in that test: -0.5517. The wash on each
    strip is its mean over the strip's half of its section: so the strips tile the wing, and the wash next to the tip
    vortices counts once, wherever the sections end. (Over intervals centered on the strips' Gauss points, the drawings'
    x_np spread over 0.036 chords, and one section put it 0.033 chords ahead of AVL.) Each of the lifting line's panels
    takes the mean incidence of the strips under it (`trefftz_wake._section_shares`): sampled at the panels' points, the strips
    of a wing in 8 sections got almost no weight in its lift, and x_np was 0.03 chords further ahead.
    """
    assert [_x_np_of_canard_and_wing_in_sections(n) for n in (1, 2, 4, 8)] == pytest.approx([-0.5517] * 4, abs=0.02)


def test_canard_wash_on_a_wing_drawn_in_sections_does_not_depend_on_the_drawing():
    """The x_np of `test_canard_wash_on_a_wing_drawn_in_sections` is the same, within 0.006 chords, however many sections
    the wing is drawn in: the same wing. (The drawings spread by 0.0063 while the panels took the strips' loads
    interpolated between the strips; by 0.0041 with each section's load as the line through its strips,
    `trefftz_wake._section_shares`.)"""
    x_np = [_x_np_of_canard_and_wing_in_sections(n) for n in (1, 2, 4, 8)]
    assert max(x_np) - min(x_np) < 0.006


def test_panels_take_the_mean_of_each_sections_load():
    """
    Each panel of the wake's lifting line takes the mean over its width of the strips' load, seen in each section as the
    line through its two strips (`trefftz_wake._section_shares`), moved to the panel's point by its slope from its first
    moment: so a load linear along the wing gives its value at the point, a section split in two where its load is
    straight changes nothing, and every section counts by how much of the panel it covers. Against a fine trapezoidal
    rule of the sections' lines, with the panels' edges outside the roundings at the edges.
    """
    from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.trefftz_wake import _section_shares

    def strips_of(ends):
        start, end = np.repeat(ends[:-1], 2), np.repeat(ends[1:], 2)
        outer = np.tile([-1.0, 1.0], len(ends) - 1)
        return start, end, outer, start + (0.5 + outer / 12**0.5) * (end - start)

    ends = np.array([0.0, 0.11, 0.2, 0.45, 0.8, 1.0])  # Sections, closer than the panels, their ends off the roundings
    edges = np.array([0.0, 0.3, 0.62, 1.0])
    at = np.array([0.18, 0.47, 0.9])  # The panels' points, off their middles
    start, end, outer, position = strips_of(ends)
    shares, forward = _section_shares(start, end, outer, edges, at)
    assert np.sum(forward, axis=1) == pytest.approx(1, abs=1e-14)
    assert forward @ (2 - 3 * position) == pytest.approx(2 - 3 * at, abs=1e-14)
    assert np.sum(shares, axis=1) == pytest.approx((end - start) / 2, abs=1e-14)
    load = np.sin(7 * position) + (position > 0.45)  # Not straight, and with a step at a cross-section
    for i in range(3):
        x = np.linspace(edges[i], edges[i + 1], 200001)
        k = np.clip(np.searchsorted(ends, x, side="right") - 1, 0, len(ends) - 2)
        a, b = load[2 * k], load[2 * k + 1]
        middle, length = (ends[k] + ends[k + 1]) / 2, ends[k + 1] - ends[k]
        f = (a + b) / 2 + (b - a) * (x - middle) * 3**0.5 / length
        width, m = edges[i + 1] - edges[i], (edges[i] + edges[i + 1]) / 2
        mean = np.trapezoid(f, x) / width
        moment = np.trapezoid(f * (x - m), x)
        # (The trapezoidal rule is off by about 1e-6 at the step)
        assert forward[i] @ load == pytest.approx(mean + (at[i] - m) * 12 * moment / width**3, abs=1e-5)
    # A section split where its load is straight: the same panels' loads
    straight = 1 + 2 * position + (position > 0.45)
    split_ends = np.insert(ends, 4, 0.6)
    s_start, s_end, s_outer, s_position = strips_of(split_ends)
    _, split_forward = _section_shares(s_start, s_end, s_outer, edges, at)
    assert split_forward @ (1 + 2 * s_position + (s_position > 0.45)) == pytest.approx(forward @ straight, abs=1e-14)


@pytest.mark.parametrize("insert", [(1, 0.5), (2, 0.4)])
def test_collinear_cross_sections_change_nothing(insert):
    """
    The same wing, drawn with one more cross-section on a straight part of it, gives the same results (2pi sections, at
    an angle of attack, where each section's load is straight): Feather's notched V-tail laid flat (vtail29), with a
    cross-section in the jump of its chord or outboard. The corners of the quarter-chord line and of the chord are
    rounded within widths of the planform (`trefftz_wake._planform_widths`), and the panels take each section's load as
    the line through its strips (`_section_shares`). (With the rounding within the neighbouring sections, and the
    panels' loads interpolated between the strips, the lift moved by 4e-3; layout30 section 4.)
    """

    class TwoPiAirfoil(asb.Airfoil):
        def get_aero_from_neuralfoil(self, *, alpha_deg, **kwargs):
            CL = 2 * np.pi * np.radians(alpha_deg)
            return {"CL": CL, "CD": 0 * CL, "CM": 0 * CL}

    span = np.sinspace(0, 0.201, 6, reverse_spacing=True)
    chords = np.array([0.0006, 0.0059, 0.2945, 0.2432, 0.2514, 0.0125])
    points = np.stack([-0.58 * chords, span, 0 * span], axis=1)
    i, t = insert
    drawings = [(points, chords), (np.insert(points, i + 1, points[i] + t * (points[i + 1] - points[i]), axis=0),
                                   np.insert(chords, i + 1, chords[i] + t * (chords[i + 1] - chords[i])))]  # fmt: skip
    results = []
    for p, c in drawings:
        wing = asb.Wing(
            symmetric=True,
            xsecs=[asb.WingXSec(xyz_le=xyz, chord=chord, airfoil=TwoPiAirfoil("naca0003")) for xyz, chord in zip(p, c)],
        )
        airplane = asb.Airplane(wings=[wing], s_ref=0.06, c_ref=0.15, b_ref=0.4, xyz_ref=[0.1, 0, 0])
        results.append(asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=10, alpha_deg=4)).run())
    for key in ("CL", "CD", "Cm"):
        assert float(results[1][key]) == pytest.approx(float(results[0][key]), rel=1e-9)


def test_mean_ln_between_sheets_far_apart():
    """
    The mean ln distance between two sheets of the wake (`trefftz_wake._mean_ln_between_sheets`) that are short against
    the distance between them, (L1 + L2) / 2 from 1e-4 to 0.05 of it, where it takes its series in full, against the mean
    by 16 x 16 Gauss-Legendre points, which is exact to rounding there. The closed form alone, whose four corners cancel
    by L1 L2 / distance^2, was off by up to 3e-6 there (and by percents in float32).
    """
    import numpy as onp

    from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.trefftz_wake import _mean_ln_between_sheets

    rng = onp.random.default_rng(0)
    n = 60
    rho, ratio = 10 ** rng.uniform(-4, onp.log10(0.05), n), 10 ** rng.uniform(-3, 0, n)  # (L1 + L2) / (2 distance), L1 / L2
    distance, direction = rng.uniform(0.1, 6, n), rng.uniform(0, 2 * onp.pi, (3, n))
    middle_1 = rng.uniform(-3, 3, (n, 2))
    middle_2 = middle_1 + distance[:, None] * onp.stack([onp.cos(direction[0]), onp.sin(direction[0])], axis=1)
    L1 = 2 * rho * distance * ratio / (1 + ratio)
    L2 = 2 * rho * distance - L1
    halves = [L[:, None] / 2 * onp.stack([onp.cos(d), onp.sin(d)], axis=1) for L, d in ((L1, direction[1]), (L2, direction[2]))]
    a = onp.concatenate([middle_1 - halves[0], middle_2 - halves[1]])
    b = onp.concatenate([middle_1 + halves[0], middle_2 + halves[1]])
    mean = _mean_ln_between_sheets(onp.insert(a, 0, 0.0, axis=1), onp.insert(b, 0, 0.0, axis=1), 0.0, onp.arange(n), n + onp.arange(n))
    s, w = onp.polynomial.legendre.leggauss(16)
    p = middle_1[:, None, :] + s[None, :, None] * halves[0][:, None, :]  # Pairs x points x (y, z)
    q = middle_2[:, None, :] + s[None, :, None] * halves[1][:, None, :]
    distances = onp.linalg.norm(p[:, :, None, :] - q[:, None, :, :], axis=-1)
    expected = onp.einsum("i,j,kij->k", w, w, onp.log(distances)) / 4
    assert mean == pytest.approx(expected, rel=0, abs=1e-14)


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
    """In an optimization, the wings act on each other through the Trefftz plane of `AirplaneWake`, which has no vortex
    cores, so no solid-core block is called (with `WingWake`'s horseshoes, there was one for all pairs of wings); the
    lift is that of numbers."""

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
    x_tail = opti.variable(init_guess=4, lower=1, upper=10)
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
    x_tail = opti.variable(init_guess=4, lower=1, upper=10)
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
    Compares the side force slope of an isolated V-tail with wind tunnel tests, relative to the lift slope of the same
    tail without dihedral, both at zero angles, as measured: Purser and Campbell, "Experimental Verification of a
    Simplified Vee-Tail Theory and Analysis of Available Data on Complete Models with Vee Tails", NACA Report 823, 1945,
    Fig. 5 (tail surface A: aspect ratio 5.55, taper 0.39, NACA 0012, at a Reynolds number of 199,000 on its mean
    geometric chord, "Test conditions"). AVL 3.40 with the lift slope of the airfoil from the "xsmall" model there (1.38 *
    2 pi, much higher than the measured one) gives -0.2156; with 2 pi, -0.2352. It was 70% too high.
    """
    aspect_ratio, taper = 5.55, 0.39
    mean_chord = 2 / 3 * 4 / aspect_ratio / (1 + taper) * (1 + taper + taper**2) / (1 + taper)
    velocity = 199e3 * asb.Atmosphere().kinematic_viscosity() / mean_chord

    def run(dihedral):
        return asb.AeroBuildup(
            make_vee(
                aspect_ratio=aspect_ratio, taper=taper, dihedral=dihedral, airfoil="naca0012"
            ),
            asb.OperatingPoint(velocity=velocity),
        ).run_with_stability_derivatives(p=False, q=False, r=False)

    ratio = run(38.8)["CYb"] / run(0)["CLa"]
    assert ratio == pytest.approx(-0.0149 / 0.0675, rel=0.25)


@pytest.mark.xfail(
    strict=True,
    reason="The neutral point is 0.170 chords behind the reference point, against converged AVL's 0.191 (5.0: within "
    "0.015). By parts (lanes13/wash13/design.md, section 2): the wing's own Cma, 0.255 against AVL's 0.224 (-0.006 c); "
    "the V-tail alone 2.3% low in Cma (-0.008 c); the interference on Cma 5% over AVL's (-0.005 c); the wing's CLa "
    "(-0.002 c). So it is mostly not the wash between the wings",
)
def test_vee_tail_behind_a_wing():
    """
    Compares the static margin and the directional stability with AVL 3.40 (`cl_alpha_factor=1`), for a wing with a
    V-tail at 35 degrees of dihedral, converged: 32 x 8, 64 x 12 and 96 x 8 cosine spaced panels per half wing give
    0.1907, 0.1905 and 0.1910, and Cnb 0.0447 (with the vortex core off, 0.186 and 0.0441). With one effective aspect
    ratio for all loads, they were 0.157 and 0.079.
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
    assert -aero["Cma"] / aero["CLa"] == pytest.approx(0.191, abs=0.015)
    assert aero["Cnb"] == pytest.approx(0.0447, rel=0.15)


@pytest.mark.parametrize("n_sections", [1, 8])
@pytest.mark.parametrize("aspect_ratio, avl", [(4, -0.3346), (12, -0.6307)])
def test_roll_damping(aspect_ratio, avl, n_sections):
    """
    Compares Clp with AVL 3.40 for flat wings, converged (32 x 12 and 48 x 16 cosine-spaced panels per half wing agree to
    1e-4), with the lift slope of the airfoil from the "xsmall" model at alpha = 0 (`cl_alpha_factor` 0.964 and 1.009 at
    the Reynolds numbers 2.05e6 and 6.85e5; with 2 pi, -0.3375 and -0.6273). With one effective aspect ratio for all
    loads, it was 52% and 20% too strong.
    """
    aero = asb.AeroBuildup(
        make_vee(aspect_ratio, dihedral=0, n_sections=n_sections),
        asb.OperatingPoint(velocity=60),
    ).run_with_stability_derivatives(alpha=False, beta=False, q=False, r=False)
    assert aero["Clp"] == pytest.approx(avl, rel=0.2)


def test_number_of_sections_does_not_matter():
    """
    Splitting the sections of a tapered wing with one airfoil changes nothing, also not with roll, pitch and yaw rates.
    With the velocity at the center of each section only, `Clp`, `Cnp` and `Clr` of one section were 22% to 36% lower.
    That holds to 0.04% with NeuralFoil's "xsmall". With larger networks, six sections move `Clp` by up to 1.1%
    ("small", the default: `CLa` 0.4%, `Cma`, `Clb` and `Cmq` 0.6%; "medium" 0.7%, "large" 1.1%), a known limit.
    """

    def run(n_sections, model_size="xsmall"):
        wing = make_vee(8, dihedral=4, airfoil="naca2412", taper=0.5, sweep=15).wings[0]
        return asb.AeroBuildup(
            asb.Airplane(
                wings=[wing.subdivide_sections(n_sections) if n_sections > 1 else wing],
                s_ref=0.5,
                c_ref=0.25,
                b_ref=2,
            ),
            asb.OperatingPoint(velocity=60, alpha_deg=3, beta_deg=2),
            model_size=model_size,
        ).run_with_stability_derivatives()

    for model_size, rel in (("xsmall", 3e-3), ("small", 1.2e-2)):
        one, many = run(1, model_size), run(6, model_size)
        for key in ("CL", "CD", "Cm", "CLa", "Cma", "Clb", "Clp", "Cnp", "Clr", "Cmq"):
            assert one[key] == pytest.approx(many[key], rel=rel), (model_size, key)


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
    # The blend of the airfoils' moments over each section is integrated at two points: 0.0011 off here, and so with
    # Kulfan airfoils, whose pieces are their exact blends (0.0008 where the pieces' airfoils were blends of 100 points
    # by the fraction of the length, farther from the surface, and from the blend that the analyses see)
    assert one["Cm"] == pytest.approx(many["Cm"], abs=1.5e-3)

    opti = asb.Opti()
    tip_chord = opti.variable(0.3, lower=0.1, upper=1)
    tip_twist = opti.variable(-4.0, lower=-8, upper=8)
    aero = run(make_airplane(tip_chord, tip_twist))
    # CL 0.5 is reachable within the bounds: with washout's basic load spread by the lifting line, the lowest CL here
    # is 0.42 (chord 1, twist -8; AVL 0.37), where the strips' own response gave 0.25
    opti.subject_to(aero["CL"] == 0.5)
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
    (lift and profile drag), each with the velocity of the air where it acts: the air does no work on their pitching
    moments, as on a section in steady rotation (Lamb, Hydrodynamics, ch. VI). These forces are those of the same
    airplane whose sections have no moment, and so is its power, to rounding. (`AeroBuildup`'s strips keep couples
    of their own, whose forces its loads hold, so there only the power of the airplanes with and without moments is
    compared.)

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

    # The power of the forces alone. In `AeroBuildup`, a strip in rotation keeps two couples even without the airfoil's
    # moment: that of its trailing legs on the wing, and the camber moment of the rotation (thin-airfoil theory). Each has
    # its force, F . u = omega . C (the legs' net force, and the drag on the moment), which its sectional loads hold, so
    # that their power is not that of these loads alone. The lifting lines keep the camber moment too, whose power is
    # taken out below.
    if Analysis is not asb.AeroBuildup:
        # The force on each panel acts at its center, but that on its chordwise legs at their middles, where it is
        # normal to the flow, and so has no power: take it out.
        trailing_edges = [
            _get_points_on_strip(1, front, back, twin._wake_direction)
            for front, back in (
                (twin.front_left_vertices, twin.back_left_vertices),
                (twin.front_right_vertices, twin.back_right_vertices),
            )
        ]
        leg_forces, leg_moments = _compute_chordwise_leg_loads(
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
        # The sections' couples, those of the camber moment of the rotation (`_get_moment_of_curvature()`)
        couples = (
            twin.moments_geometry
            - np.concatenate(leg_moments, axis=1)
            - np.cross(twin.vortex_centers - np.array(twin.xyz_ref), forces)
        )
        power = power - np.sum(couples @ rotation_g)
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
    "aspect_ratio, dihedral, avl", [(4, 45, 0.00637), (4, 0, 0.00653), (8, 0, 0.00786)]
)
def test_induced_drag_due_to_roll_rate(aspect_ratio, dihedral, avl):
    """
    Compares CDi at a roll rate of 0.3 V / b with the Trefftz-plane result of AVL 3.40 (`cl_alpha_factor=1`; the same to
    3 digits with 32 and 64 strips). It is -4% to +4% here.
    AVL's sections are linear, so it is a fair reference only where NeuralFoil's are nearly so: the outer strips of the
    AR 4 wings meet the flow at about 7 degrees here. At 0.6 V / b (13 degrees; AVL 0.0255 to 0.0315), their lift is up to
    10% above linear, and AeroBuildup gives 7% to 13% more induced drag than AVL, while its wake gives the drag of its own
    load within 1% of AVL.
    """
    airplane = make_vee(aspect_ratio, dihedral)
    op_point = asb.OperatingPoint(velocity=60)
    op_point.p = 0.3 * op_point.velocity / airplane.b_ref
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
    wing_aero = analysis._wing_aerodynamics(airplane.wings[0])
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
        ([[0, 0], [4, 0], [4, 1], [3, 1]], 0.0352),
        ([[0, 0], [4, 0], [4, 1], [0.4, 1]], 0.0360),
        ([[0, 0], [4, 0.5], [0, 1]], 0.0378),
    ],
    ids=["C-wing to y 3", "C-wing to y 0.4", "diamond"],
)
def test_induced_drag_of_a_wing_that_folds_back(points, avl):
    """
    Compares two C-wings and a diamond, each drawn as one wing, with the Trefftz-plane result of AVL 3.40 at 64 strips
    per section (converged: 48 strips give 0.0351, 0.0359 and 0.0376; 12 strips gave the diamond 0.0345). They are
    within 7% here, the diamond the farthest.
    """
    assert get_normalized_induced_drag(points) == pytest.approx(avl, rel=0.12)


def test_induced_drag_of_a_box_wing():
    """
    A box wing, drawn as one wing, must have more induced drag than the optimum: 0.030 for a height of 1/8 of the span,
    with the approximation of Prandtl, "Induced Drag of Multiplanes", NACA TN 182, 1924. Compares it with the
    Trefftz-plane result of AVL 3.40 at 64 strips per section (48 strips: 0.0341 and 0.0301), open by 0.2 between the
    upper wing's ends and closed. AVL jumps by 13% as the box closes: closing it removes two tip vortices of opposite
    sign, a singular limit in potential flow (AVL at 32 strips: 0.0350, 0.0340, 0.0332, 0.0326 and 0.0300 for gaps of
    0.6, 0.2, 0.06, 0.02 and 0).
    """
    optimum = (1 + 0.45 / 8) / (1.04 + 2.81 / 8) / (np.pi * 8)
    drags = [
        get_normalized_induced_drag([[0, 0], [4, 0], [4, 1], [y, 1]]) for y in (0.1, 0)
    ]
    assert optimum < drags[-1] < 1.2 * optimum
    assert drags == pytest.approx([0.0342, 0.0303], rel=0.02)


@pytest.mark.parametrize(
    "points",
    [
        *([[0, 0, 0], [0, 4, 0], [0, 4, h], [0, 0, h]] for h in (0.1, 0.1017, 0.1104, 0.1156)),
        *([[0, 0, 0], [0, 4, h / 2], [0, 0, h]] for h in (0.4068, 0.5625, 1.62, 1.6758)),
    ],
    ids=lambda points: f"{'box' if len(points) == 4 else 'diamond'} {points[-1][2]}",
)
def test_wing_that_folds_back_over_itself_drawn_as_one_wing(points):
    """
    A low box and a diamond (chord 1, half span 4), each drawn as one wing: their upper parts, turned over, lie on the
    lower ones. The strips' uniform incidence asked those parts for loads opposite on both, the nearly singular mode of
    stacked sheets, and their lattices did not line up, so the group solve passed through poles: a lift of -30 and a
    drag of -3e8 at a box height of 0.1017, and NaN in the diamond (stackB28). Each is compared with the same geometry
    drawn as one wing per part, which is within 1.5% of a converged vortex lattice (48 x 16 per section). The one-wing
    drawing is still up to 10% short of both at these heights (stackB28's design.md), a fault of its own: this test is
    about the poles. (The diamond's two parts now chain tip to tip, a closed loop, and equal the one wing:
    `test_diamond_of_two_wings_is_the_diamond_of_one`.)
    """
    op_point = asb.OperatingPoint(velocity=60, alpha_deg=4, beta_deg=2)
    af = asb.Airfoil("naca0010")

    def run(parts):
        wings = [asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=q, chord=1, airfoil=af) for q in part]) for part in parts]
        return asb.AeroBuildup(asb.Airplane(wings=wings, xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8), op_point).run()

    one, parts = run([points]), run(list(zip(points[:-1], points[1:])))
    assert all(np.isfinite(one[k]) for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn"))
    assert one["CL"] == pytest.approx(parts["CL"], rel=0.12)
    assert 0.01 < one["CD"] < 0.03


def test_c_wing_drawn_as_one_wing_whose_top_part_lies_close_over_its_main_part():
    """
    A C-wing (chord 1, half span 4) drawn as one Wing, its top part at a height h of 0.04 to 0.06 folding inward to y = 2.
    The top part's trailing vortices pass 0.05 chords over the main part's 3/4-chord points, and within one wing they
    stayed concentrated lines (as for the vertices of an aligned lattice), while drawn as Wings of their own they are
    sheets: the lifting line had a pole near h = 0.0502 (CL 0.124 and CD < 0 at 0.05, NaN at 0.0502; cwing39). Sections
    that do not touch now see each other's vortices as sheets, as Wings of their own do: smooth and finite, and the same
    as the C-wing drawn as three Wings (chained into one group), to 2e-8 there.
    """
    heights = (0.04, 0.045, 0.05, 0.0502, 0.051, 0.055, 0.06)
    values = [_folded([[0, 0, 0], [0, 4, 0], [0, 4, h], [0, 2, h]], split=False) for h in heights]
    assert all(np.isfinite(v[k]) for v in values for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn"))
    CL = [float(v["CL"]) for v in values]
    assert max(CL) - min(CL) < 0.01 * min(CL)
    assert all(0.01 < float(v["CD"]) < 0.02 for v in values)
    parts = _folded([[0, 0, 0], [0, 4, 0], [0, 4, 0.0502], [0, 2, 0.0502]], split=True)
    for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        assert float(parts[k]) == pytest.approx(float(values[3][k]), rel=1e-5, abs=1e-7), k


@pytest.mark.parametrize("fin", [False, True])
def test_c_wing_whose_top_part_lies_close_over_its_main_part_with_a_tail(fin):
    """
    The C-wing above, drawn as one Wing, with a tail behind it (and a fin on the tail, off its vertices). The C-wing folds,
    so its own terms take the split panels, which have no pole; but the tail, which does not fold, took its induced drag
    from the C-wing's plain panels too, cut across its folds, whose solve is singular near h = 0.0502: CD 0.037 at 0.0505
    and -0.005 at 0.05125 (jump43). The drag between them now takes the split panels where either folds: CD is flat in h,
    as the tail's share of a vortex lattice's induced drag is (7.9e-4 at h 0.05 and at 0.3).
    """
    af = asb.Airfoil("naca0010")
    others = [asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=q, chord=c, airfoil=af) for q, c in (([4, 0, 0.3], 0.5), ([4.2, 1.2, 0.3], 0.3))])]
    if fin:
        others.append(asb.Wing(xsecs=[asb.WingXSec(xyz_le=q, chord=c, airfoil=af) for q, c in (([4.05, 0.37, 0.3], 0.45), ([4.35, 0.37, 1.2], 0.3))]))
    heights = (0.045, 0.05, 0.0502, 0.0505, 0.05075, 0.05125, 0.056)
    CD = [float(_folded([[0, 0, 0], [0, 4, 0], [0, 4, h], [0, 2, h]], split=False, others=others)["CD"]) for h in heights]
    assert max(CD) - min(CD) < 1e-4, CD


@pytest.mark.parametrize("h", [0.26, 0.2813, 0.2814, 0.4, 1.0])
def test_diamond_of_two_wings_is_the_diamond_of_one(h):
    """
    A diamond (chord 1, half span 4, height h) drawn as two symmetric wings, both with their roots on the plane of
    symmetry and their tips meeting. With their mirror images, they are a closed loop. Each was a group of its own, and
    their mutual feedback's loop gain passed 1 at h = 0.2814: a pole, with CD 4.2 and Cn flipping sign (multi32). Chained
    tip to tip, with both roots kept on the plane (no tip at the second's root), they are the diamond drawn as one wing.
    """
    op_point = asb.OperatingPoint(velocity=60, alpha_deg=4, beta_deg=2)
    af = asb.Airfoil("naca0010")
    points = [[0, 0, 0], [0, 4, h / 2], [0, 0, h]]

    def run(parts):
        wings = [asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=q, chord=1, airfoil=af) for q in part]) for part in parts]
        return asb.AeroBuildup(asb.Airplane(wings=wings, xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8), op_point).run()

    one, parts = run([points]), run(list(zip(points[:-1], points[1:])))
    assert 0.01 < parts["CD"] < 0.03
    for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        assert parts[k] == pytest.approx(one[k], rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("h", [0.3, 0.45, 0.461, 1.0])
def test_c_wing_of_three_wings_is_the_c_wing_of_one(h):
    """
    A C-wing (chord 1, half span 4, its top part at height h folding inward by 2) drawn as three symmetric wings: the
    fin's root on the main wing's tip, the top part's tip on the fin's. The top part was a group of its own, as the
    fin's root was taken, and the feedback between both groups had a loop gain up to 1.65 at small heights, passing 1
    near h = 0.46: a pole, with CD 2.2 at 0.461 (multi32, fold38). Chained through the fin, the three are one wing of all,
    as the C-wing drawn as one wing (since cwing41, which gives the chain the split panels of the wing of all too, to
    rounding; before, CY differed by up to 1.1e-5 and Cl by 1.5e-6: fold38 §4).
    """
    op_point = asb.OperatingPoint(velocity=60, alpha_deg=4, beta_deg=2)
    af = asb.Airfoil("naca0010")
    points = [[0, 0, 0], [0, 4, 0], [0, 4, h], [0, 2, h]]

    def run(parts):
        wings = [asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=q, chord=1, airfoil=af) for q in part]) for part in parts]
        return asb.AeroBuildup(asb.Airplane(wings=wings, xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8), op_point).run()

    one, parts = run([points]), run(list(zip(points[:-1], points[1:])))
    assert 0.01 < parts["CD"] < 0.02
    assert parts["CL"] == pytest.approx(one["CL"], rel=1e-5)
    assert parts["CD"] == pytest.approx(one["CD"], rel=1e-4)
    for k in ("CY", "Cl", "Cm", "Cn"):
        assert parts[k] == pytest.approx(one[k], abs=2e-5)


@pytest.mark.parametrize(
    "z, y_root, inner",
    [
        (0.0, 0.0, ()), (0.001, 0.0, ()), (0.015, 0.0, ()), (0.0, 0.05, ()), (0.0, 0.5, ()), (0.0, 0.0, (3.985,)),
        (0.0, 0.0, tuple(4 * np.sin(np.linspace(0, np.pi / 2, 25))[1:-1])),
    ],
    ids=[
        "coplanar", "0.1% c apart", "1.5% c apart", "rooted at y 0.05", "rooted at y 0.5", "a section 1.5% c from the tips",
        "25 sine-spaced sections",
    ],
)
def test_tandem_whose_tips_line_up(z, y_root, inner):
    """
    Two rectangular wings (chord 1, semispan 4), one behind the other a gap of 0.02 to 0.16 chords, in one plane or up to
    1.5% of a chord apart, the rear one's root on the plane or off it: their tips lie within the band in which wings chain
    tip to tip. Chained, the wing of all ran back along its own trace in the y-z plane, with no direction there: NaN at
    gaps below 0.1 (referee36 B1; with the root on the plane since loop33, off it before), and a bump in Cm with 0.1% of a
    chord between the planes. No chain joins wings whose traces lie on each other: the results are finite, and with the
    root on the plane as smooth over the gap as beyond the band (gaps of 0.1 and more, where no version chains them).
    (With the root off the plane, the rear root, an end, lies on the front wing's line in the y-z plane: within the x band
    of `_touching`, the wake takes it as a T, a smooth rise of CL by 5-8% toward a gap of 0.1, which this test leaves.)
    Also with cross-sections near the tips (`inner`, along the same line): within 4% of a chord of the junction, they
    once did not count as lying on the other wing's line, and the NaN came back (int41).
    """
    import numpy as onp

    op_point = asb.OperatingPoint(velocity=60, alpha_deg=4, beta_deg=2)
    af = asb.Airfoil("naca0010")
    keys = ("CL", "CD", "CY", "Cl", "Cm", "Cn")

    def wing(x, z, y_root=0.0):
        return asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[x, y, z], chord=1, airfoil=af) for y in (y_root, *inner, 4)])

    def run(gap):
        airplane = asb.Airplane(wings=[wing(0, 0), wing(1 + gap, z, y_root)], xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8)
        aero = asb.AeroBuildup(airplane, op_point).run()
        return [float(aero[k]) for k in keys]

    gaps = onp.arange(1, 9) * 0.02
    values = onp.array([run(gap) for gap in gaps])
    assert onp.all(onp.isfinite(values))
    if y_root != 0:
        return
    for k, key in enumerate(keys):  # Each coefficient monotone over the gap, and within 2% of its range of a cubic
        first = onp.diff(values[:, k])
        assert onp.all(onp.sign(first) == onp.sign(first[0])), key
        fit = onp.polyval(onp.polyfit(gaps, values[:, k], 3), gaps)
        assert onp.max(onp.abs(fit - values[:, k])) < 0.02 * onp.ptp(values[:, k]), key


def _folded(points, split, others=()):
    """A wing of chord 1 through `points` (half span 4), as one symmetric Wing, or as one per part (`split`), and `others`."""
    af = asb.Airfoil("naca0010")
    parts = list(zip(points[:-1], points[1:])) if split else [points]
    wings = [asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=list(q), chord=1, airfoil=af) for q in part]) for part in parts] + list(others)
    airplane = asb.Airplane(wings=wings, xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8)
    return asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=60, alpha_deg=4, beta_deg=2)).run()


def test_c_wing_of_three_wings_has_no_pole():
    """
    A C-wing (chord 1, half span 4) whose upper part, at a height h, folds inward to y = 2, drawn as three symmetric
    Wings: over the heights near the end of the pole it had (the coupling of two groups, with a loop gain up to 1.65;
    CD 2.2 at 0.461), CD stays within 10% of the same C-wing drawn as one Wing (0.0134 to 0.0136 there), as it is at
    h = 0.3. The three now chain into one group (fold38).
    """
    for h in (0.44, 0.45, 0.455, 0.46, 0.465, 0.47):
        points = [[0, 0, 0], [0, 4, 0], [0, 4, h], [0, 2, h]]
        assert float(_folded(points, split=True)["CD"]) == pytest.approx(float(_folded(points, split=False)["CD"]), rel=0.1), h


@pytest.mark.parametrize(
    "h, fin", [(1e-6, False), (1e-4, False), (1e-3, False), (0.01, False), (0.015, False), (0.03, False), (0.3, False), (1e-4, True)]
)
def test_c_wing_of_three_wings_at_small_heights_is_the_c_wing_of_one(h, fin):
    """
    The C-wing of `test_c_wing_of_three_wings_has_no_pole`, its upper part at heights h down to 1e-6 of the chord. Below
    0.04 the vertical part, shorter than the bands in which ends touch, seemed folded back onto the main part and had
    both ends on each tip, so no chain joined the three; the upper part's ends were T's on the main part; and the
    vertical part's narrow panels kept their own equations: NaN at h 1e-6, 1e-5, 0.003 and 0.01, CL -305 and CD 4,368 at
    1e-4 (cwing41). Chained, with the split panels of the wing of all, the three are the C-wing drawn as one Wing. Also
    with a tail and a fin standing on it off its vertices (`fin`), a T on the split panels, whose layouts took no wing of
    all: CL -3.1 and CD 44.5 off at 1e-4 (int41).
    """
    points = [[0, 0, 0], [0, 4, 0], [0, 4, h], [0, 2, h]]
    af = asb.Airfoil("naca0010")
    others = [
        asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[4, 0, 0.3], chord=0.5, airfoil=af), asb.WingXSec(xyz_le=[4.2, 1.2, 0.3], chord=0.3, airfoil=af)]),
        asb.Wing(xsecs=[asb.WingXSec(xyz_le=[4.05, 0.37, 0.3], chord=0.45, airfoil=af), asb.WingXSec(xyz_le=[4.35, 0.37, 1.2], chord=0.3, airfoil=af)]),
    ] if fin else []
    one, parts = _folded(points, split=False, others=others), _folded(points, split=True, others=others)
    for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        assert float(parts[k]) == pytest.approx(float(one[k]), rel=1e-9, abs=1e-12), k


def test_c_wing_whose_upper_part_lies_very_close_over_its_main_part_has_no_poles():
    """
    The C-wing of `test_c_wing_of_three_wings_has_no_pole` drawn as one Wing and as three, at heights of its upper part
    where CD had poles (1.8e-4 to 1.8e-3 of the chord; CD 7.5e9 at 1.79782974e-3): CD within 1% of that at 1e-5 and
    CL within 0.1%. The narrow panels of the split layout, between their own equations and the interpolation from their
    neighbours, blended both into one row, which passed through a singular system; both rows are now solved together
    in least squares, every other row exactly (spikes42).
    """
    CL_CD = lambda h, split: [float(_folded([[0, 0, 0], [0, 4, 0], [0, 4, h], [0, 2, h]], split=split)[k]) for k in ("CL", "CD")]
    CL, CD = CL_CD(1e-5, False)
    for h, split in [(h, False) for h in (1.8197e-4, 3.9582e-4, 5.4013e-4, 8.0353e-4, 8.1283e-4, 1.7980e-3, 1.79782974e-3, 1.8030e-3)] + [
        (1.79782974e-3, True)
    ]:
        CL_h, CD_h = CL_CD(h, split)
        assert CD_h == pytest.approx(CD, rel=0.01), (h, split)
        assert CL_h == pytest.approx(CL, rel=1e-3), (h, split)


def test_c_wing_in_an_optimization_started_above_the_narrow_band_has_no_poles():
    """
    The C-wing of `test_c_wing_whose_upper_part_lies_very_close_over_its_main_part_has_no_poles` in an `Opti` whose
    initial guess puts its upper part at 0.1 of the chord, where no panel is narrow, evaluated where the optimizer may take
    it, at heights where CD had poles: the same CD and CL as with numbers there. Held as "between at the initial guess",
    the narrow panels kept the blended row there (CD 2.5e9 at 1.79782974e-3; int42).
    """
    opti = asb.Opti()
    h = opti.variable(init_guess=0.1)
    aero = _folded([[0, 0, 0], [0, 4, 0], [0, 4, h], [0, 2, h]], split=False)
    for target in (5.4013e-4, 1.79782974e-3):
        opti.set_initial(h, target)
        with_numbers = _folded([[0, 0, 0], [0, 4, 0], [0, 4, target], [0, 2, target]], split=False)
        for key in ("CL", "CD"):
            assert float(opti.initial()(aero[key])) == pytest.approx(float(with_numbers[key]), rel=1e-6), (target, key)


_BOX_OF_THREE_WINGS_FAULT = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Known fault: a box drawn as three Wings differs from the same one drawn as one Wing (at a height of 2: Cl "
    "-0.0026 against -0.0101). Draw it as one Wing (the guide AeroBuildup, 'Known limitations')",
)


@pytest.mark.parametrize(
    "points",
    [
        pytest.param([[0, 0, 0], [0, 4, 0], [0, 4, 1], [0, 0, 1]], marks=_BOX_OF_THREE_WINGS_FAULT, id="box 1"),
        pytest.param([[0, 0, 0], [0, 4, 0], [0, 4, 2], [0, 0, 2]], marks=_BOX_OF_THREE_WINGS_FAULT, id="box 2"),
        pytest.param([[0, 0, 0], [0, 4, 0], [0, 4, 1], [0, 3, 1]], id="C-wing folded by 1"),  # (Cm 0.0056 against 0.0025 before fold38)
    ],
)
def test_box_and_c_wing_of_three_wings_are_the_drawing_of_one(points):
    """
    A box and a C-wing (chord 1, half span 4) drawn as three symmetric Wings, one per part, and as one: the same surface,
    so the same results, as for the diamond (`test_diamond_of_two_wings_is_the_diamond_of_one`).
    """
    one, parts = _folded(points, split=False), _folded(points, split=True)
    for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        assert float(parts[k]) == pytest.approx(float(one[k]), rel=0.02, abs=2e-4), k


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Known fault: the rear root of a tandem rooted off the plane of symmetry lies on the front wing's line in the "
    "y-z plane, so the wake takes it as a T on the front wing: at a gap of 0.02 chords, CL 5.7% below that of the rear "
    "root on the plane and Cm 19% (beyond the gap of 0.1, 0.4 to 0.6% and 1.5% at most; int37 section 2)",
)
def test_tandem_rooted_off_the_plane_is_the_tandem_rooted_on_it():
    """
    The tandem of `test_tandem_whose_tips_line_up` (chord 1, semispan 4, in one plane), its rear wing rooted on the plane
    of symmetry and 5% of a chord off it, which a symmetric Wing bridges: at gaps from 0.02 to 0.16 chords, CL within
    1.5% and Cm within 3% of each other, as beyond a gap of 0.1, where the two differ by 0.6% in CL at most.
    """
    af = asb.Airfoil("naca0010")
    op_point = asb.OperatingPoint(velocity=60, alpha_deg=4, beta_deg=2)

    def run(gap, y_root):
        wings = [
            asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[x, y, 0], chord=1, airfoil=af) for y in (y0, 4)])
            for x, y0 in ((0, 0.0), (1 + gap, y_root))
        ]
        return asb.AeroBuildup(asb.Airplane(wings=wings, xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8), op_point).run()

    for gap in (0.02, 0.04, 0.06, 0.08, 0.1, 0.16):
        on, off = run(gap, 0.0), run(gap, 0.05)
        assert float(off["CL"]) == pytest.approx(float(on["CL"]), rel=0.015), gap
        assert float(off["Cm"]) == pytest.approx(float(on["Cm"]), rel=0.03), gap


def test_dihedral_in_optimization():
    """Finds the V-tail with the smallest area that has a given lift slope and side force slope."""
    opti = asb.Opti()
    dihedral = opti.variable(init_guess=20, lower=0, upper=90)
    span = opti.variable(init_guess=1, lower=0.1)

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
    A fin on a fuselage gets the aspect ratio A_eff = (A_v(B) / A_v) A_v of USAF DATCOM (1978), Eq. 5.3.1.1-a, with A_v
    that of its panel extended to the axis of the fuselage, and Fig. 5.3.1.1-22a for the ratio. Without a fuselage, and
    one radius away from it, nothing changes. For this fin (taper 1, b_v / 2 r_1 = 2.5) the chart gives 1.42, read to
    +-0.02; A_v / A_exposed = 6.25 / 2.5 / 2 = 1.25. On a fuselage much larger than the fin, the fuselage is a wall: the
    fin's side force is then about that of a fin of twice the span in a reflection plane, CLa(2 A) / CLa(A), 1.33 to 1.5
    times that of the fin alone, never more than twice.
    """

    def factor(airplane):
        aero = asb.AeroBuildup(airplane, asb.OperatingPoint())
        fuselage_xsecs = [fuselage._stack_xsecs() for fuselage in airplane.fuselages]
        return aero._fins_on_fuselages(airplane.wings[0], fuselage_xsecs)[0]

    assert factor(make_fin_on_fuselage(radius=1e-6)) == pytest.approx(1, abs=1e-4)
    assert factor(make_fin_on_fuselage()) / 1.25 == pytest.approx(1.42, abs=0.02)
    assert factor(make_fin_on_fuselage(gap=0.5)) == pytest.approx(1)  # One radius away

    alone = get_side_force_of_fin(make_fin_on_fuselage(gap=10))
    assert 1.3 < get_side_force_of_fin(make_fin_on_fuselage(radius=20)) / alone < 2

    # If a fuselage bends and tapers, its cross-section at the middle of the fin's root counts. At x = 9.5, it has its
    # center at z = 0.5, and a radius of 0.4. A fin from its surface (z = 0.9) to z = 2.5 has the same b_v / 2 r_1 = 2.5
    # and A_v / A_exposed = 1.25 as the fin on the cylinder.
    tapered = make_fin_on_fuselage()
    tapered.parts[-1].xsecs = [  # The fuselage
        asb.FuselageXSec(xyz_c=xyz_c, radius=radius)
        for xyz_c, radius in [
            ((0, 0, 0), 0.1),
            ((8, 0, 0), 0.64),
            ((12, 0, 4 / 3), 0),
        ]
    ]
    for xsec, z in zip(tapered.parts[0].xsecs, (0.9, 2.5)):  # The fin
        xsec.xyz_le = np.array([9, 0, z])
    assert factor(tapered) == pytest.approx(factor(make_fin_on_fuselage()), rel=1e-3)

    # The size of the fuselage in the direction of the fin counts: its height here, and its width for a fin on its side
    tall = make_fin_on_fuselage()
    for xsec in tall.parts[-1].xsecs:  # The fuselage
        xsec.width, xsec.height = 0.4, 1
    assert factor(tall) == pytest.approx(factor(make_fin_on_fuselage()), rel=1e-3)
    for xsec in tall.parts[-1].xsecs:
        xsec.width, xsec.height = 1, 0.4
    for xsec in tall.parts[0].xsecs:
        xsec.xyz_le = np.array([xsec.xyz_le[0], xsec.xyz_le[2], 0])
    assert factor(tall) == pytest.approx(factor(make_fin_on_fuselage()), rel=1e-3)

    on_fuselage = get_side_force_of_fin(make_fin_on_fuselage())
    alone = get_side_force_of_fin(make_fin_on_fuselage(gap=10))
    assert 1.3 < on_fuselage / alone < factor(make_fin_on_fuselage())


def test_fin_on_a_rolled_flat_fuselage():
    """
    A frame that rolls a flat fuselage turns its height with it (each cross-section's `xyz_up`): a fin on its side, and
    its fuselage, rolled together, get the end-plate factor of the fin on top.
    """

    def flat_with_fin(angle_deg=None):
        airplane = make_fin_on_fuselage(radius=0.2)  # The fin's root on top of the fuselage, 0.2 m above its axis
        for xsec in airplane.parts[-1].xsecs:  # The fuselage, twice as wide
            xsec.width, xsec.height = 1, 0.4
        if angle_deg is not None:
            airplane.parts = [
                asb.Group(
                    frame=asb.Frame(axis="x", angle_deg=angle_deg),
                    parts=list(airplane.parts),
                )
            ]
        return airplane

    def factor(airplane):
        aero = asb.AeroBuildup(airplane, asb.OperatingPoint())
        fuselages = aero.airplane.fuselages
        return aero._fins_on_fuselages(
            aero.airplane.wings[0], [fuselage._stack_xsecs() for fuselage in fuselages]
        )[0]

    on_top = factor(flat_with_fin())
    assert on_top == pytest.approx(factor(make_fin_on_fuselage(radius=0.2)), rel=1e-12)
    for angle_deg in (0, 90, -90, 30):
        assert factor(flat_with_fin(angle_deg)) == pytest.approx(on_top, rel=1e-9)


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
        asb.AeroBuildup(airplane, op_point)._fins_on_fuselages(
            airplane.wings[0], [fuselage._stack_xsecs() for fuselage in airplane.fuselages]
        )[0]
        for airplane in (
            make_fin_on_fuselage(x=x - 0.5)  # The middle of the root is at x
            for x in (11, 12, 12.25, 12.5, 19, 0, -0.25, -0.5, -7)
        )
    ]
    # USAF DATCOM (1978), Fig. 5.3.1.1-22a: 1.42 +- 0.02 for this fin, times A_v / A_exposed = 1.25
    assert factors[0] == factors[1] == pytest.approx(1.42 * 1.25, abs=0.03)
    assert 1 < factors[2] < factors[1]
    assert factors[3:5] == [1, 1]
    assert factors[5:] == pytest.approx(factors[1:5])


@pytest.mark.parametrize(
    "pod, direction",
    [([1.3, -0.12], [0, 1]), ([1.274887475, -0.05], [1, 0])],
    ids=["pod tangent to the wing's line", "a strip's middle over the pod's axis"],
)
def test_crossflow_of_a_pod_through_a_wing_has_one_slope(pod, direction):
    """
    The crossflow of a fuselage at a wing's strips (`AeroBuildup._crossflow_of_fuselages`) is a field of the point alone,
    equal inside and outside on the fuselage's surface, so the results are C1 as a pod moves through a wing. Before, the
    field inside depended on which side of the fuselage the strip's middle was, and was zero on the inner side: here, the
    slope of CL by the pod's height jumped from -0.023 to +2.38 where the pod touched the wing's line, and by its span
    station from -0.058 to +0.002 where a strip's middle passed over the pod's axis.
    """
    from aerosandbox.numpy._dispatch import gradient_of

    airfoil = asb.Airfoil("naca2412")
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1.0, airfoil=airfoil),
            asb.WingXSec(xyz_le=[0.2, 3, 0], chord=0.5, airfoil=airfoil),
        ],
    )

    def coefficients(shift):
        y, z = pod[0] + direction[0] * shift, pod[1] + direction[1] * shift
        fuselage = asb.Fuselage(
            xsecs=[
                asb.FuselageXSec(xyz_c=np.stack([x + 0 * shift, y, z]), radius=r)
                for x, r in [(-0.6, 0.0), (-0.3, 0.12), (0.8, 0.12), (1.4, 0.0)]
            ]
        )
        airplane = asb.Airplane(wings=[wing], fuselages=[fuselage], xyz_ref=[0.3, 0, 0], s_ref=5, c_ref=0.8, b_ref=6)
        return asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=5)).run()

    for key in ("CL", "Cl", "Cm"):
        slopes = [
            float(np.get_value(gradient_of(lambda s: coefficients(s)[key], asb.Opti().variable(init_guess=side * 1e-8))))
            for side in (-1, 1)
        ]
        assert slopes[0] == pytest.approx(slopes[1], rel=1e-3, abs=1e-5), (key, slopes)


def test_gradient_of_a_fin_on_a_pointed_fuselage_whose_radius_is_a_variable():
    """
    A fin on the tail cone of a fuselage whose nose and tail are pointed, with radii that are formulas of a variable (R * 0
    at the ends, as in Peter's transport aircraft): the derivatives of its forces with respect to R must be finite and equal
    central differences. The square root of the fuselage's extent at a cross-section of radius 0 gave 0/0.
    """
    airfoil = asb.Airfoil("naca0012")

    def run(radius):
        fuselage = asb.Fuselage(
            xsecs=[
                asb.FuselageXSec(xyz_c=[x, 0, 0], radius=r)
                for x, r in [(0, radius * 0), (1, radius), (4, radius), (6, radius * 0)]
            ]
        )
        fin = asb.Wing(
            xsecs=[
                asb.WingXSec(xyz_le=[4.8, 0, 0.2], chord=1, airfoil=airfoil),
                asb.WingXSec(xyz_le=[5.3, 0, 1.4], chord=0.5, airfoil=airfoil),
            ]
        )
        aero = asb.AeroBuildup(
            asb.Airplane(wings=[fin], fuselages=[fuselage], s_ref=1, c_ref=1, b_ref=1),
            asb.OperatingPoint(velocity=50, beta_deg=3),
        ).run()
        return [aero[key] for key in ("Y", "D", "n_b")]

    x = cas.MX.sym("x")
    gradient = cas.Function("gradient", [x], [cas.jacobian(cas.vertcat(*run(x)), x)])(0.4).full().ravel()
    finite_difference = (np.array(run(0.4 + 1e-5)) - np.array(run(0.4 - 1e-5))) / 2e-5
    assert np.all(np.isfinite(gradient))
    assert gradient == pytest.approx(finite_difference, rel=1e-6)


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


@pytest.mark.parametrize("fin_at_unknown_x", [False, True])
def test_opposite_loads_are_known_zeros_in_symmetric_flow(monkeypatch, fin_at_unknown_x):
    """
    In symmetric flow, the loads that are opposite on both sides of a symmetric airplane are zero, and known to be in an
    optimization, so that the lifting line's response to them is left out of the graph. In sideslip, it stays. A fin
    that `translate()` placed at an unknown x is in the plane of symmetry, too.
    """
    opti = asb.Opti()
    marker = opti.parameter(0.0)
    get_wing_strips = asb.AeroBuildup._get_wing_strips

    def marked(self, *args, **kwargs):  # The response, with a parameter that only it contains
        strips = get_wing_strips(self, *args, **kwargs)
        assert strips is not None
        strips.wake.response_opposite = strips.wake.response_opposite + marker
        return strips

    monkeypatch.setattr(asb.AeroBuildup, "_get_wing_strips", marked)
    alpha = opti.variable(init_guess=3.0)
    airplane = make_airplane_with_control_surfaces()
    if fin_at_unknown_x:
        airplane.wings = [*airplane.wings[:-1], airplane.wings[-1].translate([opti.variable(init_guess=0.0), 0, 0])]
    for beta_deg in (0, 1):
        aero = asb.AeroBuildup(
            airplane,
            asb.OperatingPoint(velocity=30, alpha_deg=alpha, beta_deg=beta_deg),
        ).run()
        symbol = cas.symvar(to_casadi(marker))[0]
        assert cas.depends_on(to_casadi(aero["CL"]), symbol) == (beta_deg != 0)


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
        # CasADi's engine writes a step over an axis of n elements another way once the number of points exceeds n^2
        # (`_is_short` in `optimization/_casadi_engine.py`), with n up to the 4 strips of this wing: from 17 points on,
        # the graph must not grow at all.
        airplane = make_wing_airplane(airfoil="naca2412")
        assert get_n_nodes(airplane, n_points=60) == get_n_nodes(airplane, n_points=20)
    else:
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
        options: dict[str, Any] = {**kwargs, "xtr_upper": 0.05, "xtr_lower": 0.05}
        return original(self, *args, **options)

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


@pytest.mark.parametrize(
    "right_half",
    [
        [([0, 0, 0], 1.0, 0, "naca0012"), ([0.2, 1.5, 0.1], 0.5, 0, "naca0012")],
        [([0, 0, 0], 1.0, 0, "naca4412"), ([0.1, 0.8, 0.04], 0.8, -2, "naca2412"), ([0.3, 1.5, 0.12], 0.4, -5, "naca2412")],
        [([0, 0, 0], 1.0, 3, "naca4412"), ([0.1, 0.8, 0.04], 0.8, 1, "naca2412"), ([0.3, 1.5, 0.12], 0.4, -2, "naca2412")],
    ],
    ids=["symmetric airfoil", "camber and washout", "twisted root with dihedral"],
)
def test_wing_given_as_two_halves(right_half):
    """
    A wing given as two wings on one side each, a right one from its root and a left one from its tip to its root on the
    plane of symmetry, must give the same results as one half with `symmetric=True`, as the same wing given from tip to
    tip does. Analyzed as two wings on one side each, the roll damping was 54% too high.
    """

    def xsecs(points):
        return [
            asb.WingXSec(xyz_le=xyz, chord=chord, twist_deg=twist, airfoil=asb.Airfoil(name))
            for xyz, chord, twist, name in points
        ]

    left_half = [([x, -y, z], *rest) for (x, y, z), *rest in reversed(right_half)]
    results = [
        asb.AeroBuildup(
            asb.Airplane(wings=wings, xyz_ref=[0.25, 0, 0], s_ref=2.2, c_ref=0.8, b_ref=3),
            asb.OperatingPoint(velocity=20, alpha_deg=4, beta_deg=5, p=0.3, q=0.2, r=0.25),
        ).run_with_stability_derivatives()
        for wings in (
            [asb.Wing(symmetric=True, xsecs=xsecs(right_half))],
            [asb.Wing(xsecs=xsecs(right_half)), asb.Wing(xsecs=xsecs(left_half))],
        )
    ]
    half, two = results
    coefficients = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
    # The wake's solves are regularized by 1e-9 of each panel's own influence (`trefftz_wake._regularized`): two
    # wings joined at the root and one symmetric wing differ by that much of the loads, about 1e-11 in CD, CY and Cn here.
    for key in coefficients:
        assert two[key] == pytest.approx(half[key], rel=1e-9, abs=1e-10)
    for key in [k + v for k in coefficients for v in "abpqr"]:
        assert two[key] == pytest.approx(half[key], rel=1e-6, abs=1e-7)


@pytest.mark.parametrize(
    "fins_y, twist",
    [([0.35], 0.0), ([0.3, -0.3], 0.0), ([0.79], 0.0), ([0.0], -2.0)],
    ids=["one fin", "twin fins", "one fin at the tip", "a central fin on a twisted tail"],
)
def test_fin_on_a_tail_given_as_two_halves(fins_y, twist):
    """
    Fins standing on a tail given as two halves from the plane of symmetry must give the same results as on the same tail
    as one symmetric Wing: the halves are its two sides, so a T on one has its vertex on both, as on a symmetric wing,
    and loads both. The halves gave no vertex at the T, and the other half no part of the fin's load: one fin at 0.35 of
    the semispan had 2.4% less CL, 20% less CY and 31% less Cm (referee33 M2). A central fin on a twisted tail, whose
    root is off the tail's quarter chord: the bridge between the halves sheds its vortex at the left half's root, which
    only the right half's T took to the fin, so the halves were no mirror images (CY 5.4e-6 at beta = p = r = 0 on the
    airplane of `test_symmetric_airplanes.py`).
    """
    af = asb.Airfoil("naca0010")

    def wing(points, chords, symmetric=False, twist=0.0):
        xsecs = [asb.WingXSec(xyz_le=p, chord=c, twist_deg=twist, airfoil=af) for p, c in zip(points, chords)]
        return asb.Wing(symmetric=symmetric, xsecs=xsecs)

    fins = [wing([[2, y, 0.2], [2.12, y, 0.68]], [0.4, 0.28]) for y in fins_y]
    tails = (
        [wing([[2, 0, 0.2], [2, 0.8, 0.2]], [0.4, 0.4], symmetric=True, twist=twist)],
        [wing([[2, 0, 0.2], [2, 0.8, 0.2]], [0.4, 0.4], twist=twist), wing([[2, 0, 0.2], [2, -0.8, 0.2]], [0.4, 0.4], twist=twist)],
    )
    symmetric, halves = [
        asb.AeroBuildup(
            asb.Airplane(wings=[wing([[0, 0, 0], [0.1, 2, 0.1]], [0.6, 0.4], symmetric=True), *tail, *fins], xyz_ref=[0.3, 0, 0], s_ref=2.0, c_ref=0.5, b_ref=4.0),
            asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=3, p=0.1, q=0.02, r=0.05),
        ).run()
        for tail in tails
    ]
    for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        assert halves[key] == pytest.approx(symmetric[key], rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("gap, vlm", [(0.1, 2.949), (1.0, 1.355)], ids=["10% of the chord", "one chord"])
def test_two_panels_with_a_root_gap(gap, vlm):
    """
    The wing of `test_wing_given_as_two_halves` ("camber and washout") drawn as two panels whose roots lie a gap apart,
    against asb.VortexLatticeMethod converged in its spanwise panels (12, 24 and 48 per section, cosine, 6 chordwise:
    within 0.001). Each panel's root vortex washes the other's strips up, concentrated near its root; the strips' coupled
    loads take it as the lifting line does, spread along each panel. Taken by each strip at full strength, a gap of 10%
    of the chord gave 5.4% more lift slope than the VLM (and of 2%, 2.1 times as much before the wash of other wings was
    taken over each strip's own half of its section).
    """
    right_half = [([0, gap / 2, 0], 1.0, 0), ([0.1, 0.8, 0.04], 0.8, -2), ([0.3, 1.5, 0.12], 0.4, -5)]
    left_half = [([x, -y, z], chord, twist) for (x, y, z), chord, twist in reversed(right_half)]
    airfoils = ["naca4412", "naca2412", "naca2412"]
    wings = [
        asb.Wing(
            xsecs=[
                asb.WingXSec(xyz_le=xyz, chord=chord, twist_deg=twist, airfoil=asb.Airfoil(name))
                for (xyz, chord, twist), name in zip(half, names)
            ]
        )
        for half, names in ((right_half, airfoils), (left_half, airfoils[::-1]))
    ]
    CL = [
        asb.AeroBuildup(
            asb.Airplane(wings=wings, xyz_ref=[0.3, 0, 0], s_ref=2.0, c_ref=0.8, b_ref=3.0), asb.OperatingPoint(velocity=20, alpha_deg=alpha)
        ).run()["CL"]
        for alpha in (3.5, 4.5)
    ]
    assert (CL[1] - CL[0]) * 180 / np.pi == pytest.approx(vlm, rel=0.05)


@pytest.mark.parametrize(
    "symmetric, side",
    [(False, -1), (True, 1), (True, -1)],
    ids=["left panel", "symmetric wing", "symmetric wing given by its left half"],
)
def test_wing_does_not_depend_on_the_order_of_its_cross_sections(symmetric, side):
    """
    Positive twist is nose-up whatever the order of a wing's cross-sections (5.0's rule), so a left panel, and a symmetric
    wing, give the same results from root to tip as from tip to root, with twist, camber, a flap and, on a symmetric wing,
    an aileron. Before, the strips' normals followed the rule and the rest of the model did not: the left panel's lift
    slope changed its sign. A symmetric wing given by its left half is the same wing as given by its right half; before,
    it was analyzed from its tip (a V past 90 degrees of dihedral jumped there).
    """
    points = [([0, 0, 0], 1.0, 2), ([0.1, 0.8, 0.06], 0.8, -1), ([0.3, 1.5, 0.16], 0.4, -4)]

    def make_wing(order, side=side):
        xsecs = [
            asb.WingXSec(xyz_le=[x, side * y, z], chord=chord, twist_deg=twist, airfoil=asb.Airfoil("naca4412"))
            for (x, y, z), chord, twist in points
        ][::order]
        # The flap on the section from the root, on the cross-section where that section starts in this order; the
        # aileron's deflection is that of the right half's
        surfaces = [asb.ControlSurface(name="flap", deflection_deg=10)]
        if symmetric:
            surfaces.append(asb.ControlSurface(name="aileron", symmetric=False, hinge_point=0.8, deflection_deg=5 * side))
        xsecs[0 if order == 1 else 1].control_surfaces = surfaces
        return asb.Wing(symmetric=symmetric, xsecs=xsecs)

    def run(wing):
        return asb.AeroBuildup(
            asb.Airplane(wings=[wing], xyz_ref=[0.25, 0, 0], s_ref=2.2, c_ref=0.8, b_ref=3),
            asb.OperatingPoint(velocity=20, alpha_deg=4, beta_deg=5, p=0.3, q=0.2, r=0.25),
        ).run_with_stability_derivatives()

    root_to_tip, tip_to_root = [run(make_wing(order)) for order in (1, -1)]
    drawings = [tip_to_root] + ([run(make_wing(1, side=1))] if symmetric and side == -1 else [])
    assert root_to_tip["CLa"] > 1  # It lifts: its strips' normals and the rest of the model agree
    for key in [k + v for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn") for v in ("", *"abpqr")]:
        for drawing in drawings:
            assert drawing[key] == pytest.approx(root_to_tip[key], rel=1e-9, abs=1e-12)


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
        value = opti.value(symbolic[key], opti.initial())
        assert value == pytest.approx(numeric[key], rel=tolerance, abs=tolerance / 100)


@pytest.mark.parametrize(
    "points, chords, CD_induced, Cl",
    [
        ([(-2.31, -4, 0), (2.31, 4, 0)], [0.8, 0.8], 0.00314, -0.0369),
        ([(0, -5, 0), (0, 0, 0), (0, 3, 0)], [1, 1, 1], 0.00314, -0.0229),
        ([(0, -4, 0), (0, 0, 0), (0, 3.6, 1.7)], [1, 1, 1], 0.00415, -0.0384),
        ([(0, -4, 0), (0, 4, 0), (0.3, 4.1, 1.2)], [1, 1, 0.7], 0.00458, -0.0551),
        ([(0, -4, -1.5), (0, 4, 1.5)], [1, 1], 0.00490, -0.0519),
    ],
    ids=["oblique", "longer left", "dihedral right", "winglet right", "banked"],
)
def test_roll_damping_of_wings_whose_halves_differ(points, chords, CD_induced, Cl):
    """
    The rolling moment and the induced drag of wings that roll, from AVL 3.40 (with `cl_alpha_factor=1`, from the
    Trefftz plane), converged: 16, 32 and 64 spanwise by 8 chordwise panels agree within 0.3%, and 1.5% for the winglet
    (these are the 64). Each wing is one AVL surface, so AVL's vortex core does not act. It gave up to 100% more moment,
    and only 34% to 62% of the induced drag, when it did not tell the equal and the opposite loads of the two halves apart.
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
    assert aero["Cl"] == pytest.approx(Cl, rel=0.12)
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
    x0 = opti.value(opti.x, opti.initial())

    def lift(velocity, tip_chord):
        # `NonlinearLiftingLine` also has vortex strengths. Any will do, since nothing is solved.
        return float(get_lift(np.concatenate([[velocity, tip_chord], x0[2:] + 1])))

    assert lift(20, 0.5) > 100
    assert np.isnan(lift(-20, 0.5))
    assert np.isnan(lift(20, -0.1))
    if not is_implicit:
        assert lift(0, 0.5) == pytest.approx(0, abs=1e-9)
        assert lift(20, 0) > 100


def _wing_of(points, symmetric=False):
    return asb.Wing(
        symmetric=symmetric,
        xsecs=[asb.WingXSec(xyz_le=xyz, chord=chord, twist_deg=twist, airfoil=asb.Airfoil(name)) for xyz, chord, twist, name in points],
    )


_WINGLET = [0.2 + 0.15, 1.5 + 0.3 * np.cos(np.radians(48.8)), 0.1 + 0.3 * np.sin(np.radians(48.8))]
_LOW_WINGLET = [0.2 + 0.15, 1.5 + 0.3 * np.cos(np.radians(18.8)), 0.1 + 0.3 * np.sin(np.radians(18.8))]  # Folds 15 degrees
_HALF = [([0, 0, 0], 1.0, 0, "naca2412"), ([0.2, 1.5, 0.1], 0.5, -2, "naca2412")]
_UNTWISTED = [([0, 0, 0], 1.0, 2, "naca2412"), ([0.2, 1.5, 0.1], 0.5, 0, "naca2412")]
_TAIL = [
    _wing_of([([2.0, 0, 0], 0.35, 0, "naca0010"), ([2.1, 0.6, 0], 0.25, 0, "naca0010")], symmetric=True),
    _wing_of([([2.0, 0, 0], 0.4, 0, "naca0010"), ([2.2, 0, 0.5], 0.25, 0, "naca0010")]),
]


def _mirrored(points):
    return [([x, -y, z], *rest) for (x, y, z), *rest in reversed(points)]


@pytest.mark.parametrize(
    "one, other",
    [
        (lambda: [_wing_of(_HALF, True), *_TAIL], lambda: [_wing_of(_HALF), _wing_of(_mirrored(_HALF)), *_TAIL]),
        (
            lambda: [_wing_of(_HALF, True), _wing_of([([0.3, 0, 0], 0.6, 0, "naca0010"), ([0.6, 0, 0.5], 0.3, 0, "naca0010")])],
            lambda: [_wing_of(_HALF), _wing_of(_mirrored(_HALF)), _wing_of([([0.3, 0, 0], 0.6, 0, "naca0010"), ([0.6, 0, 0.5], 0.3, 0, "naca0010")])],
        ),
        (
            lambda: [_wing_of([*_HALF, (_WINGLET, 0.25, -2, "naca2412")], True)],
            lambda: [_wing_of([*_HALF, (_WINGLET, 0.25, -2, "naca2412")]), _wing_of(_mirrored([*_HALF, (_WINGLET, 0.25, -2, "naca2412")]))],
        ),
        (  # (Untwisted where they meet: there, each wing's frame is its own, and the wing drawn as one has a frame between)
            lambda: [_wing_of([*_UNTWISTED, (_WINGLET, 0.25, 0, "naca2412")], True)],
            lambda: [_wing_of(_UNTWISTED, True), _wing_of([_UNTWISTED[-1], (_WINGLET, 0.25, 0, "naca2412")], True)],
        ),
        (
            lambda: [_wing_of([*_UNTWISTED, (_WINGLET, 0.25, 0, "naca2412")], True), *_TAIL],
            lambda: [_wing_of(_UNTWISTED, True), _wing_of([_UNTWISTED[-1], (_WINGLET, 0.25, 0, "naca2412")], True), *_TAIL],
        ),
        (
            lambda: [_wing_of([*_UNTWISTED, (_LOW_WINGLET, 0.25, 0, "naca2412")], True)],
            lambda: [_wing_of(_UNTWISTED, True), _wing_of([_UNTWISTED[-1], (_LOW_WINGLET, 0.25, 0, "naca2412")], True)],
        ),
    ],
    ids=[
        "two halves with a tail and a fin",
        "a fin on the root of two halves",
        "two halves that fold",
        "a winglet as its own wing",
        "a winglet as its own wing, with a tail and a fin",
        "a winglet as its own wing that folds 15 degrees",
    ],
)
def test_wings_that_meet_at_their_ends_act_as_one_wing(one, other):
    """
    Wings that meet at their ends act as one wing, whatever the drawing (Peter, 2026-12-27): equal drawings give equal
    results, to the size of the wake's regularization (the 1e-9 that keeps the modes of a group of touching wings
    invertible, `trefftz_wake._Wake`). Before, these differed by up to 1.2 (Cma of two halves with a tail and a fin).
    A winglet folds by 45 degrees, where the wing drawn as one has the panels of each section, and by 15 degrees, inside
    the fold blend; with a tail and a fin, the joined drawing's plain panels reach the tail too (`_joined_plain`).
    """
    results = [
        asb.AeroBuildup(
            asb.Airplane(wings=wings(), xyz_ref=[0.3, 0, 0], s_ref=2.0, c_ref=0.8, b_ref=3),
            asb.OperatingPoint(velocity=20, alpha_deg=4, beta_deg=5, p=0.3, q=0.2, r=0.25),
        ).run_with_stability_derivatives()
        for wings in (one, other)
    ]
    coefficients = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
    for key in coefficients + tuple(k + v for k in coefficients for v in "abpqr"):
        assert results[1][key] == pytest.approx(results[0][key], rel=1e-8, abs=1e-8)


def test_fin_off_the_plane_of_symmetry_on_a_tail():
    """
    A fin on a tail, 0.3 of the tail's semi-span from the plane of symmetry, in sideslip: the tail has a panel vertex at
    the fin's root (`trefftz_wake._tee_layouts`), so the fin's root vortex passes no collocation point of the tail. Without
    it, the cross load was near-singular, and the rolling moment was 3.8 times AVL's (and jumped with the number of
    panels). The reference is AVL 3.40 with its vortex core off, the qualified reference for fins on tails (Riley, NACA
    TN 2907), with a tail cross-section at the fin's root, 96 strips per half and 8 chordwise: CY -0.0583, Cl -0.00379
    (64 strips: -0.0601, -0.00366).
    """
    airfoil = asb.Airfoil("naca0010")
    tail = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=0.5, airfoil=airfoil) for y in (0, 1)])
    fin = asb.Wing(
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0.3, 0], chord=0.5, airfoil=airfoil),
            asb.WingXSec(xyz_le=[0.15, 0.3, 0.6], chord=0.35, airfoil=airfoil),
        ]
    )
    aero = asb.AeroBuildup(
        asb.Airplane(wings=[tail, fin], xyz_ref=[0.125, 0, 0], s_ref=1.0, c_ref=0.5, b_ref=2.0),
        asb.OperatingPoint(velocity=40, beta_deg=5),
    ).run()
    assert aero["CY"] == pytest.approx(-0.0583, rel=0.12)
    assert aero["Cl"] == pytest.approx(-0.00379, rel=0.12)


def _tail_and_fin(y_fin=0.0, twist_deg=0.0, taper=1.0, v=lambda x: x, z_fin=0.0, semi_span=1.0):
    """A tail with a fin on it, as in `test_fin_off_the_plane_of_symmetry_on_a_tail`; `v` makes the fin's chord a variable."""
    airfoil = asb.Airfoil("naca0010")
    tail = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=0.5, twist_deg=twist_deg, airfoil=airfoil),
            asb.WingXSec(xyz_le=[0, semi_span, 0], chord=0.5 * taper, twist_deg=twist_deg, airfoil=airfoil),
        ],
    )
    fin = asb.Wing(
        xsecs=[
            asb.WingXSec(xyz_le=[0, y_fin, z_fin], chord=v(0.5), airfoil=airfoil),
            asb.WingXSec(xyz_le=[0.15, y_fin, z_fin + 0.6], chord=0.35, airfoil=airfoil),
        ]
    )
    return asb.Airplane(wings=[tail, fin], xyz_ref=[0.125, 0, 0], s_ref=1.0, c_ref=0.5, b_ref=2.0)


def test_fin_leaving_a_tail_is_smooth():
    """
    A fin at 0.3 of the tail's semi-span, lifted off the tail: how far its root is on the tail (the T's weight,
    `trefftz_wake._touching`) falls from 1 to 0 between 1% and 2% of its chord, C-infinity, and the tail's vertex at the
    fin's root (`_tee_layouts`) moves back by that weight. Second differences at h and h / 2 have a ratio of 4 where the
    weight reaches 0 (z 0.00987). Before, the vertex moved all the way for any weight above 0, and back at once at 0: CD
    jumped by 0.1% and Cn by 0.15% there (a ratio of 1).
    """
    op = asb.OperatingPoint(velocity=40, alpha_deg=2, beta_deg=5)
    z = 0.00987
    results = {dz: asb.AeroBuildup(_tail_and_fin(0.3, z_fin=z + dz), op).run() for dz in (-4e-5, -2e-5, 0.0, 2e-5, 4e-5)}
    for key in ("CD", "Cn"):
        second = [results[h][key] - 2 * results[0.0][key] + results[-h][key] for h in (4e-5, 2e-5)]
        assert second[0] / second[1] == pytest.approx(4, abs=0.2)


def test_fin_on_the_root_of_a_twisted_tail():
    """
    A fin on the plane of symmetry sits on the root of a symmetric tail exactly, whatever the tail's twist or taper
    (`trefftz_wake._tee_layouts`), and its root vortex and the tail's are on each other. A twisted root's quarter chord is
    above or below the fin's root, and without this, the two vortices were a near-singular pair: on a tail with -1 degree
    of twist, the fin's side force in sideslip was 15% off the flat tail's, and with 8 / 16 / 32 / 64 panels per side it
    jumped between 1.15, 0.78, 1.30 and 0.44 times the flat tail's (which converges, as the twisted tails now do).
    """
    op = asb.OperatingPoint(velocity=40, beta_deg=5)
    flat = asb.AeroBuildup(_tail_and_fin(), op).run()
    for twist_deg, taper in ((-1.0, 1.0), (-1.0, 0.6), (2.0, 0.6)):
        aero = asb.AeroBuildup(_tail_and_fin(twist_deg=twist_deg, taper=taper), op).run()
        assert aero["CY"] == pytest.approx(flat["CY"], rel=0.02)


def test_fin_landing_on_a_tail_in_an_optimization_that_starts_with_it_off():
    """
    The fin's height a parameter of an optimization whose initial guess has the fin off the tail (2% of its chord above
    it), then set so that the fin lands on the tail. Whether there is a T is decided from the initial guess, and holds
    (`trefftz_wake._tee_layouts`), so this model has no vertex at the fin's root, also where the fin is on the tail (the
    same airplane with numbers has it): it stays finite and smooth, with second differences at h and h / 2 in a ratio
    of 4 where the fin lands and where it is on the tail.
    """
    op = asb.OperatingPoint(velocity=40, alpha_deg=2, beta_deg=5)
    opti = asb.Opti()
    z = opti.parameter(0.02)
    aero = asb.AeroBuildup(_tail_and_fin(0.3, z_fin=z), op).run()

    def at(value):
        opti.set_value(z, value)
        return {key: opti.value(aero[key]) for key in ("CL", "CD", "Cn")}

    for z_0 in (0.003, 0.0075):
        values = {d: at(z_0 + d) for d in (-2e-4, -1e-4, 0.0, 1e-4, 2e-4)}
        for key in ("CL", "CD", "Cn"):
            assert np.all(np.isfinite([v[key] for v in values.values()]))
            second = [values[h][key] - 2 * values[0.0][key] + values[-h][key] for h in (2e-4, 1e-4)]
            assert second[0] / second[1] == pytest.approx(4, abs=0.2)


def test_structure_that_is_zero_at_the_initial_guess_is_not_built(monkeypatch):
    """
    In an optimization with the geometry as variables, a straight wing of three sections (its fold weight a formula that
    is 0 at the initial guess) and a tail whose root lies off the plane of symmetry (the weight of a chain with the wing's
    tip, 0 there) build only the plain wake, with the wings in groups apart (the weight of their junction 0 there), as the
    same airplane with numbers does (`trefftz_wake._is_zero_here`), and their results at the initial guess are those
    with numbers.
    """
    from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels import trefftz_wake

    built = []
    init = trefftz_wake._Wake.__init__

    def counted(self, *args, **kwargs):
        init(self, *args, **kwargs)
        built.append((kwargs.get("split", False), self.groups))

    monkeypatch.setattr(trefftz_wake._Wake, "__init__", counted)
    airfoil = asb.Airfoil("naca0012")

    def airplane(span, tail_root):
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=[0, y, 0], chord=c, airfoil=airfoil)
                for y, c in [(0, 1), (span / 2, 0.8), (span, 0.5)]
            ],
        )
        tail = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=[3, y, 0.2], chord=0.4, airfoil=airfoil)
                for y in (tail_root, tail_root + 1)
            ],
        )
        return asb.Airplane(wings=[wing, tail], s_ref=4, c_ref=0.8, b_ref=5)

    op = asb.OperatingPoint(velocity=30, alpha_deg=3, beta_deg=2)
    opti = asb.Opti()
    span, tail_root = opti.variable(init_guess=2.5), opti.variable(init_guess=0.1)
    aero = asb.AeroBuildup(airplane(span, tail_root), op).run()
    assert built == [(False, [[0], [1]])]
    built.clear()
    with_numbers = asb.AeroBuildup(airplane(2.5, 0.1), op).run()
    assert built == [(False, [[0], [1]])]
    for key in ("CL", "CD", "Cm", "Cl", "Cn"):
        assert opti.value(aero[key], opti.initial()) == pytest.approx(with_numbers[key], rel=1e-13, abs=1e-15)


def test_structure_held_from_an_initial_guess_that_changes_warns():
    """
    The wake's structure is held from the initial guess as it is when the model is built (`np._dispatch.hold()`): a fin
    0.3 above its tail at the build joins no wing, and the solve warns once the initial guess puts the fin's root on the
    tail, since the model was built without the junction's terms. Before, the choice came from the values recorded at
    the build, and nothing said that it was out of date.
    """
    airfoil = asb.Airfoil("naca0010")
    opti = asb.Opti()
    z = opti.variable(init_guess=0.3)
    tail = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=0.5, airfoil=airfoil) for y in (0, 1)])
    fin = asb.Wing(
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0.3, z], chord=0.5, airfoil=airfoil),
            asb.WingXSec(xyz_le=[0.15, 0.3, z + 0.6], chord=0.35, airfoil=airfoil),
        ]
    )
    asb.AeroBuildup(
        asb.Airplane(wings=[tail, fin], xyz_ref=[0.125, 0, 0], s_ref=1.0, c_ref=0.5, b_ref=2.0),
        asb.OperatingPoint(velocity=40, beta_deg=5),
    ).run()
    opti.minimize((z - 0.1) ** 2)
    opti.set_initial(z, 0)
    with pytest.warns(UserWarning, match="weight of structure in AeroBuildup's wake"):
        opti.solve(verbose=False)


@pytest.mark.parametrize("start, end", [(0.0, -2.5), (-2.5, 2.0)])
def test_twist_of_a_v_tail_that_moves_its_roots_across_the_plane_warns_of_a_trailing_vortex(start, end):
    """
    Feather's V-tail (feather.py), with its twist a variable: a twist turns each root section about its own axis, which
    the dihedral tilts, so the trailing points of the two halves' roots, one point at 0 twist, cross the plane of
    symmetry. Each half's root vortex then lies within the other half's root panel (`_near_trailing`'s weight, 0 at the
    initial guess and above 0 at the solution), and the solve warns. The warning names that weight: before, it named
    only folds and wings that join, which this airplane has none of. The other way, the weight above 0 at the initial
    guess and 0 at the solution, the terms built are multiplied by 0 there: exact, and no warning (it warned, and its
    advice took a newcomer's design to a worse optimum).
    """
    airfoil = asb.Airfoil("naca0008")
    opti = asb.Opti()
    twist = opti.variable(init_guess=start)
    dihedral = np.rotation_matrix_3D(angle=np.radians(37), axis="X")
    vtail = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=dihedral @ np.array([x, y, 0]), chord=c, twist_deg=twist, airfoil=airfoil)
            for x, y, c in [(0, 0, 0.07), (0.016, 0.1, 0.052), (0.044, 0.152, 0.019)]
        ],
    )
    op_point = asb.OperatingPoint(velocity=10, alpha_deg=2)
    aero = asb.AeroBuildup(asb.Airplane(wings=[vtail]), op_point).run()
    opti.minimize((twist - end) ** 2)
    if end < 0:
        with pytest.warns(UserWarning, match="a trailing vortex near another wing's or side's panel"):
            opti.solve(verbose=False)
        return
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sol = opti.solve(verbose=False)
    plain = asb.AeroBuildup(asb.Airplane(wings=[sol(vtail)]), op_point).run()
    for key in ("CL", "CD", "Cm"):
        assert sol(aero[key]) == pytest.approx(plain[key], rel=1e-12, abs=1e-15)


def test_a_fin_lifted_off_its_tail_warns_only_of_weights_that_were_0():
    """
    A fin built on its tail (a T) and lifted off it by the solve: the T's terms, built and multiplied by its weight, 0 at
    the solution, are exact there, so neither the T's place nor its weight warns. The weights that were 0 on the tail,
    and which wings are solved together, still warn: a winglet lifted 5 mm off a tip (1.7% of its chord) has CL off by 2e-4.
    """
    airfoil = asb.Airfoil("naca0010")
    opti = asb.Opti()
    z = opti.variable(init_guess=0)
    tail = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=0.5, airfoil=airfoil) for y in (0, 1)])
    fin = asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, 0.3, z], chord=0.5, airfoil=airfoil), asb.WingXSec(xyz_le=[0.15, 0.3, z + 0.6], chord=0.35, airfoil=airfoil)])
    airplane = asb.Airplane(wings=[tail, fin], xyz_ref=[0.125, 0, 0], s_ref=1.0, c_ref=0.5, b_ref=2.0)
    asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=40, beta_deg=5)).run()
    opti.minimize((z - 0.3) ** 2)
    with pytest.warns(UserWarning, match="weight of structure in AeroBuildup's wake") as caught:
        opti.solve(verbose=False)
    messages = " ".join(str(w.message) for w in caught)
    assert "(a T)" not in messages and "whether a T in AeroBuildup's wake has weight" not in messages


@pytest.mark.parametrize("y_fin", [0.0, 0.3])
def test_fin_on_a_tail_with_geometry_as_variables(y_fin):
    """
    In an optimization, a fin on a tail has the same model as with numbers (`trefftz_wake._tee_layouts`: which panel of
    the tail it sits on comes from the initial guess, and its place from the geometry): at the initial guess, the
    results are those of the same airplane with numbers. Before, the tail kept its panels without a vertex at the fin's
    root with geometry as variables: with the fin at 0.3 of the tail's semi-span, the lift was twice that with numbers.
    """
    op = asb.OperatingPoint(velocity=40, alpha_deg=2, beta_deg=5)
    with_numbers = asb.AeroBuildup(_tail_and_fin(y_fin, twist_deg=-1.0, taper=0.6), op).run()
    opti = asb.Opti()
    aero = asb.AeroBuildup(_tail_and_fin(y_fin, twist_deg=-1.0, taper=0.6, v=lambda x: opti.variable(init_guess=x)), op).run()
    for key in ("CL", "CY", "Cl", "Cm", "Cn"):
        assert opti.value(aero[key], opti.initial()) == pytest.approx(with_numbers[key], rel=1e-10, abs=1e-12)


def test_fin_on_a_tail_whose_span_is_a_parameter_past_the_panel_of_its_build():
    """
    With the tail's semi-span a parameter, built at 1, the fin at 0.3 lies between the tail's vertices 1 and 2, on its
    panel 1; at the semi-span 0.3 / sin(pi / 8) it passes vertex 2, onto panel 2. The model holds the panel
    (`trefftz_wake._tee_layouts`), and the fin's place goes on along its line, so on both sides of vertex 2 it is the model
    of the same airplane with numbers. Before, its place was clipped to the panel's end: the moved vertex stayed while
    the fin moved on, and the slope of CL in the semi-span was 0.66 on one side of the vertex and 0.08 on the other,
    where NumPy's is 0.073 on both.
    """
    op = asb.OperatingPoint(velocity=40, alpha_deg=2, beta_deg=5)
    opti = asb.Opti()
    semi_span = opti.parameter(1.0)
    aero = asb.AeroBuildup(_tail_and_fin(0.3, twist_deg=-1.0, taper=0.6, semi_span=semi_span), op).run()
    at_vertex = 0.3 / np.sin(np.pi / 8)
    for b in (at_vertex - 1e-3, at_vertex, at_vertex + 1e-3):
        opti.set_value(semi_span, b)
        with_numbers = asb.AeroBuildup(_tail_and_fin(0.3, twist_deg=-1.0, taper=0.6, semi_span=b), op).run()
        for key in ("CL", "CY", "Cl", "Cn"):
            assert opti.value(aero[key]) == pytest.approx(with_numbers[key], rel=1e-9, abs=1e-12)


def test_fins_on_two_tails_in_any_order():
    """
    A fin off the plane of symmetry on a tail, and another on a canard: each tail has a panel vertex at its fin's root
    (`trefftz_wake._tee_layouts`), whatever the order of the wings. Before, only the first T found had one, so the results
    depended on that order (the lift 0.204 against 0.251).
    """
    airfoil = asb.Airfoil("naca0010")
    tail = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=0.5, airfoil=airfoil) for y in (0, 1)])
    fin = asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, 0.3, 0], chord=0.5, airfoil=airfoil), asb.WingXSec(xyz_le=[0.15, 0.3, 0.6], chord=0.35, airfoil=airfoil)])
    canard = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[-2, y, 0.1], chord=0.3, airfoil=airfoil) for y in (0, 0.8)])
    canard_fin = asb.Wing(xsecs=[asb.WingXSec(xyz_le=[-2, 0.4, 0.1], chord=0.3, airfoil=airfoil), asb.WingXSec(xyz_le=[-1.9, 0.4, 0.4], chord=0.2, airfoil=airfoil)])
    op = asb.OperatingPoint(velocity=40, alpha_deg=2, beta_deg=5)
    results = [
        asb.AeroBuildup(asb.Airplane(wings=wings, xyz_ref=[0.125, 0, 0], s_ref=1.0, c_ref=0.5, b_ref=2.0), op).run()
        for wings in ([canard, canard_fin, tail, fin], [fin, tail, canard_fin, canard])
    ]
    for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        assert results[1][key] == pytest.approx(results[0][key], rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("ys", [(0.62, -0.58), (-0.5, 0.1, 0.55)], ids=["twin fins 0.62 and -0.58", "three fins"])
def test_fins_on_one_tail_in_any_order(ys):
    """
    Fins off the middle of one tail, not mirror images of each other, give the same results in every order of the wings:
    each fin's root has a vertex of the tail, and fins within a panel or two of each other share one, at their mean, by
    C-infinity weights of how far apart they are (`trefftz_wake._tee_layouts`). Before, only the first fin in the order
    of the wings had a vertex, and the other's root vortex stayed near the tail's collocation points: with the order, the twin
    fins' CL changed by 11% and Cn by 85%, and the three fins' CL by 87% (the spread over all orders).
    """
    op = asb.OperatingPoint(velocity=40, alpha_deg=2, beta_deg=5)
    tail, *fins = _dihedral_tail_and_fins(0.0, ys).wings
    results = [
        asb.AeroBuildup(asb.Airplane(wings=wings, xyz_ref=[0.125, 0, 0], s_ref=1.0, c_ref=0.5, b_ref=2.0), op).run()
        for wings in itertools.permutations([tail, *fins])
    ]
    for result in results[1:]:
        for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
            assert result[key] == pytest.approx(results[0][key], rel=1e-12, abs=1e-14)


def test_twin_fins_on_a_tail_are_smooth_where_they_mirror_each_other():
    """
    Twin fins drawn as two wings on a tail, at -0.6 and 0.6 + delta of its semi-span: at delta = 0 they share the tail's
    vertex on its right side, and off it each has its own vertex (`trefftz_wake._tee_layouts`), the two blended by the
    weight of the narrow panel between them, which is 0 below 2% of the fins' chord (delta about 0.01) with all its
    derivatives. So second differences at h and h / 2 have a ratio of 4, at delta = 0 (CY and Cl; CL is linear there to
    the rounding) and inside the blend (delta = 0.015). Before order21, the vertex went to the fin nearest the tail's
    root, which switched at delta = 0 where both are at mirrored places: CL and Cl kinked there (a ratio of 2).
    """
    op = asb.OperatingPoint(velocity=40, alpha_deg=2, beta_deg=5)
    airfoil = asb.Airfoil("naca0010")
    left = asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, -0.6, 0], chord=0.5, airfoil=airfoil), asb.WingXSec(xyz_le=[0.15, -0.6, 0.6], chord=0.35, airfoil=airfoil)])

    def aero(delta):
        airplane = _tail_and_fin(0.6 + delta)
        airplane.wings = [*airplane.wings, left]
        return asb.AeroBuildup(airplane, op).run()

    h = 2e-6
    for center, keys in ((0.0, ("CY", "Cl")), (0.015, ("CL", "CY", "Cl"))):
        results = {m: aero(center + m * h / 2) for m in (-2, -1, 0, 1, 2)}
        for key in keys:
            second = [results[m][key] - 2 * results[0][key] + results[-m][key] for m in (2, 1)]
            assert second[0] / second[1] == pytest.approx(4, abs=0.2)


def test_twin_fins_off_the_mirror_take_the_trend_of_a_vortex_lattice():
    """
    Twin fins at -0.6 and 0.6 + delta on a tail: as the right fin moves out by 0.12 of the semi-span, CL rises and Cl
    grows more negative, the trend of a converged vortex lattice (tail cross-sections at both fins' roots): the fin nearer
    the tip is more of an end plate. The test checks these two signs only. Each fin has its own vertex of the tail
    (`trefftz_wake._tee_layouts`); with one vertex between both fins' roots, CL fell. (For scale, not checked: the
    lattice gives CL +5.2% and Cl 24% more negative, AeroBuildup +5.1% and 18% at 8 panels per side, and +5.4 to 5.7% and
    16% at 16 and 32. CY, whose change is -2% in the lattice, is left out: AeroBuildup's is -1.2% at 8 panels per side
    and +0.1% at 16 and 32.)
    """
    op = asb.OperatingPoint(velocity=40, alpha_deg=2, beta_deg=5)
    airfoil = asb.Airfoil("naca0010")
    left = asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, -0.6, 0], chord=0.5, airfoil=airfoil), asb.WingXSec(xyz_le=[0.15, -0.6, 0.6], chord=0.35, airfoil=airfoil)])

    def aero(delta):
        airplane = _tail_and_fin(0.6 + delta)
        airplane.wings = [*airplane.wings, left]
        return asb.AeroBuildup(airplane, op).run()

    near, far = aero(0.0), aero(0.12)
    assert far["CL"] > near["CL"]
    assert far["Cl"] < near["Cl"]


@pytest.mark.parametrize(
    "ys, lifting",
    [((0.40, 0.55), 1), ((-0.5, 0.1, 0.55), 0), ((-0.5, 0.1, 0.55), 1), ((-0.5, 0.1, 0.55), 2)],
    ids=["two fins", "three fins, -0.5 lifting", "three fins, 0.1 lifting", "three fins, 0.55 lifting"],
)
def test_close_fins_on_a_tail_do_not_jump_where_one_lifts_off(ys, lifting):
    """
    Fins within two or three panels of each other on a tail's semi-span, so that they share the tail's vertices
    (`trefftz_wake._tee_layouts`); one fin's root rises off the tail through the end of its T's weight (at z about
    0.01975 of the chord), where its T is dropped by structure. A one-sided scan of steps h = 2.5e-5 of the chord across
    that end: no step exceeds 0.1 h / c, a slope far above the one there. Before, the shared vertex of two fins at 0.40
    and 0.55 stayed at the plain mean of both roots until it jumped to the first fin's root there: CY by 3.4e-4 (0.5%),
    CL by 1.3e-4 and Cn by 4.4e-6 (1.9%), in any step that crossed it; and three fins at -0.5, 0.1 and 0.55 (one
    cluster) kept one shared vertex until one lifted off, where the two left took a vertex each: CL by 1.2-3.9%.
    """
    airfoil = asb.Airfoil("naca0010")
    op = asb.OperatingPoint(velocity=40, alpha_deg=3, beta_deg=4)
    chord = 0.5
    tail = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=chord, airfoil=airfoil) for y in (0, 1)])

    def fin(y, z):
        return asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, y, z], chord=chord, airfoil=airfoil), asb.WingXSec(xyz_le=[0.15, y, z + 0.6], chord=0.35, airfoil=airfoil)])

    h = 2.5e-5
    results = [
        asb.AeroBuildup(
            asb.Airplane(
                wings=[tail, *[fin(y, z * chord if i == lifting else 0.0) for i, y in enumerate(ys)]], xyz_ref=[0.125, 0, 0], s_ref=1.0, c_ref=chord, b_ref=2.0
            ),
            op,
        ).run()
        for z in 0.0197 + h * np.arange(6)
    ]
    for key in ("CL", "CY", "Cn"):
        steps = np.diff([float(r[key]) for r in results])
        assert np.max(np.abs(steps)) < 0.1 * h


@pytest.mark.parametrize("gap", [0.006572, 0.0090474])
def test_close_fins_on_a_tail_have_no_pole_where_their_roots_touch(gap):
    """
    Two fins on a tail whose roots are 1.3% and 1.8% of their chord apart, within the T rule's band of each other
    (`trefftz_wake._touching`: 1% to 2% of the chord), where each root's vortex is partly on the other fin. Five gaps
    5e-4 m apart around each: every second difference of CL and Cl is below 2e-3. Before, the tail had a narrow panel
    between both roots with its own equation from 1e-2 of a tail panel apart (`trefftz_wake._tee_layouts`), and the
    group's matrix passed through singular at these two gaps: CL 140 and CD -2000 at 0.006572 m (the triple-fin jump).
    Now that panel has its own equation only beyond 2% of the chord (fully beyond 4%).
    """
    airfoil = asb.Airfoil("naca0010")
    op = asb.OperatingPoint(velocity=40, alpha_deg=4, beta_deg=3)
    tail = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=0.5, airfoil=airfoil) for y in (0, 1)])

    def fin(y):
        return asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=0.5, airfoil=airfoil), asb.WingXSec(xyz_le=[0.15, y, 0.6], chord=0.35, airfoil=airfoil)])

    results = [
        asb.AeroBuildup(asb.Airplane(wings=[tail, fin(0.55 - s), fin(0.55)], xyz_ref=[0.125, 0, 0], s_ref=1.0, c_ref=0.5, b_ref=2.0), op).run()
        for s in gap + 5e-4 * np.arange(-2, 3)
    ]
    for key in ("CL", "Cl"):
        values = [float(r[key]) for r in results]
        assert np.all(np.isfinite(values))
        assert np.max(np.abs(np.diff(values, 2))) < 2e-3


def test_drag_is_smooth_where_a_fin_crosses_a_vertex_of_the_wing_ahead():
    """
    Twin fins on a tail behind a wing, whose y moves one fin's trailing sheet across a panel vertex of the wing in the
    Trefftz plane (the wing's eight panels per side end at 1.5 sin(k pi / 16)). The induced drag between groups of wings
    is C1 there (`trefftz_wake._mean_ln_between_sheets`): second differences of CD at h and h / 2 have a ratio of 4.
    Before, it took the mean ln distance from the wing's vertices to the fins' sheets, whose slope jumps across the
    sheet: the drag kinked at each vertex (a ratio of 2), and its slope changed sign there, a false local minimum for an
    optimizer.
    """
    airfoil = asb.Airfoil("naca0010")
    op = asb.OperatingPoint(velocity=40, alpha_deg=4)

    def CD(y_fin):
        wing = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[-2.5, y, 0.2], chord=0.6, airfoil=asb.Airfoil("naca2412")) for y in (0, 1.5)])
        tail = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=0.5, airfoil=airfoil) for y in (0, 1)])
        fins = [
            asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, side * y_fin, 0], chord=0.5, airfoil=airfoil), asb.WingXSec(xyz_le=[0.15, side * y_fin, 0.6], chord=0.35, airfoil=airfoil)])
            for side in (1, -1)
        ]
        airplane = asb.Airplane(wings=[wing, tail, *fins], xyz_ref=[-2.2, 0, 0], s_ref=1.8, c_ref=0.6, b_ref=3.0)
        return asb.AeroBuildup(airplane, op).run()["CD"]

    y_vertex = 1.5 * np.sin(3 * np.pi / 16)
    at_vertex = CD(y_vertex)
    second = [CD(y_vertex + h) - 2 * at_vertex + CD(y_vertex - h) for h in (1e-4, 5e-5)]
    assert second[0] / second[1] == pytest.approx(4, abs=0.2)


@pytest.mark.parametrize("moved, at", [("y_fin", 1.125 - 3**0.5 / 4), ("z_wing", 0.45 - 0.1 * 3**0.5)])
def test_lift_is_smooth_where_a_sheet_of_another_group_crosses_the_end_of_a_strip(moved, at):
    """
    Twin fins on a tail behind a wing: the fins' y moves their trailing sheets across the end of one of the wing's strips
    (two per side, at the Gauss points of its section, each half the section wide: from 1.5 (3 - sqrt(3)) / 6 to
    1.125 - sqrt(3) / 4), and the wing's z moves its sheets across the end of one of the fins' strips (0.45 - 0.1
    sqrt(3)). The wash of one group on the strips of another is the normal wash averaged over the strip, with its ends
    spread over the core of the other groups' vortices (`trefftz_wake._Wake`, section 3): second differences of CL at h
    and h / 2 have a ratio of 4. Before, it was (ln(q2) - ln(q1)) / span from the mean ln distance at the strip's ends
    themselves, which kinks where a sheet crosses them (a ratio of 2; slope jumps of CL 4.2e-4 and 1.2e-2 per m).
    """
    airfoil = asb.Airfoil("naca0010")
    op = asb.OperatingPoint(velocity=40, alpha_deg=4)

    def CL(value):
        y_fin, z_wing = (value, 0.2) if moved == "y_fin" else (0.6, value)
        wing = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[-2.5, y, z_wing], chord=0.6, airfoil=asb.Airfoil("naca2412")) for y in (0, 1.5)])
        tail = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=0.5, airfoil=airfoil) for y in (0, 1)])
        fins = [
            asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, side * y_fin, 0], chord=0.5, airfoil=airfoil), asb.WingXSec(xyz_le=[0.15, side * y_fin, 0.6], chord=0.35, airfoil=airfoil)])
            for side in (1, -1)
        ]
        airplane = asb.Airplane(wings=[wing, tail, *fins], xyz_ref=[-2.2, 0, 0], s_ref=1.8, c_ref=0.6, b_ref=3.0)
        return asb.AeroBuildup(airplane, op).run()["CL"]

    at_end = CL(at)
    second = [CL(at + h) - 2 * at_end + CL(at - h) for h in (1e-4, 5e-5)]
    assert second[0] / second[1] == pytest.approx(4, abs=0.2)


def test_drag_slope_of_twin_fins_between_the_vertices_of_their_tail():
    """
    Twin fins on a tail behind a wing, between the tail's vertices 4 and 6 (at sin(k pi / 16)): the tail has a vertex at
    each fin's root by two layouts blended (`trefftz_wake._tee_layouts`), whose other vertices now stretch with it
    (`_stretched`). The drag rises with the fins' y there, converged (the tail's 64 panels per side: dCD/dy +1.1e-4,
    +1.6e-4 and +2.6e-4 at 0.75, 0.8 and 0.85). Before, a moved vertex alone made the two layouts differ by O(1 / N): the
    slope was -1.7e-4, -1.4e-4 and -1.3e-5 there, with a bump of +2.3e-3 between (a false local minimum of the drag in
    every interval, at any number of panels).
    """
    airfoil = asb.Airfoil("naca0010")
    op = asb.OperatingPoint(velocity=40, alpha_deg=4)

    def CD(y_fin):
        wing = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[-2.5, y, 0.2], chord=0.6, airfoil=asb.Airfoil("naca2412")) for y in (0, 1.5)])
        tail = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=0.5, airfoil=airfoil) for y in (0, 1)])
        fins = [
            asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, side * y_fin, 0], chord=0.5, airfoil=airfoil), asb.WingXSec(xyz_le=[0.15, side * y_fin, 0.6], chord=0.35, airfoil=airfoil)])
            for side in (1, -1)
        ]
        airplane = asb.Airplane(wings=[wing, tail, *fins], xyz_ref=[-2.2, 0, 0], s_ref=1.8, c_ref=0.6, b_ref=3.0)
        return asb.AeroBuildup(airplane, op).run()["CD"]

    for y_fin in (0.75, 0.8, 0.85):
        assert (CD(y_fin + 1e-5) - CD(y_fin - 1e-5)) / 2e-5 > 0


def _dihedral_tail_and_fins(dihedral_deg, ys):
    """A tail with dihedral and fins on it at each of `ys`, each fin's root on the tail."""
    airfoil = asb.Airfoil("naca0010")
    slope = np.tan(np.radians(dihedral_deg))
    tail = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, y * slope], chord=0.5, airfoil=airfoil) for y in (0, 1)])
    fins = [
        asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, y, abs(y) * slope], chord=0.5, airfoil=airfoil), asb.WingXSec(xyz_le=[0.15, y, 0.6], chord=0.35, airfoil=airfoil)])
        for y in ys
    ]
    return asb.Airplane(wings=[tail, *fins], xyz_ref=[0.125, 0, 0], s_ref=1.0, c_ref=0.5, b_ref=2.0)


@pytest.mark.parametrize("dihedral_deg", [5.0, 10.0])
def test_central_fin_on_a_tail_with_dihedral_is_symmetric(dihedral_deg):
    """
    A fin's load on the tail it stands on (`trefftz_wake._Wake`, the cross loads) takes the flow along the tail's
    direction where the fin's root is (`_direction_at_ends`): at a central fin, the mean of both halves. Before, it was the
    right half's for every fin: with a central fin on a tail with 5 (10) degrees of dihedral, this symmetric airplane
    rolled at beta 0 (Cl -6.1e-4, -1.3e-3), and at exactly y = 0, where AeroBuildup analyzes one side for both, CL jumped
    by 1.2% (2.5%).
    """
    op = asb.OperatingPoint(velocity=40, alpha_deg=5)
    at_zero = asb.AeroBuildup(_dihedral_tail_and_fins(dihedral_deg, [0.0]), op).run()
    for y in (1e-9, -1e-9):
        aero = asb.AeroBuildup(_dihedral_tail_and_fins(dihedral_deg, [y]), op).run()
        assert aero["Cl"] == pytest.approx(0, abs=1e-12)
        assert aero["CL"] == pytest.approx(at_zero["CL"], rel=1e-9)


@pytest.mark.parametrize("y_fin", [0.3, 0.7])
def test_fin_off_the_plane_of_symmetry_on_a_tail_with_dihedral_and_its_mirror_image(y_fin):
    """
    A fin at y and its mirror image at -y on a tail with 5 degrees of dihedral, at alpha 5: the mirror images have the
    same lift and drag, and opposite side force, rolling and yawing moments. Each wing's 3D factor in a group of touching
    wings comes from a flow along its mean normal (`trefftz_wake._Wake`, `F_ratios`), which for the tail is mirrored on its
    left side; the fin on the left took the right side's flow, so its lift was 0.9% below its mirror image's (CL 0.3439
    against 0.3468 at 0.7).
    """
    op = asb.OperatingPoint(velocity=40, alpha_deg=5)
    right, left = (asb.AeroBuildup(_dihedral_tail_and_fins(5.0, [y]), op).run() for y in (y_fin, -y_fin))
    for key, sign in (("CL", 1), ("CD", 1), ("Cm", 1), ("CY", -1), ("Cl", -1), ("Cn", -1)):
        assert left[key] == pytest.approx(sign * right[key], rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("dihedral_deg", [15.0, 25.0])
def test_fin_on_the_outer_part_of_a_polyhedral_tail(dihedral_deg):
    """
    A fin at 0.7 of the semi-span of a tail that is flat to 0.5 and then has 15 (25) degrees of dihedral, and its mirror
    image. The tail folds there, so its wake has panels with a vertex at every cross-section (`trefftz_wake.AirplaneWake`,
    blended with the plain panels by the fold weight at 15 degrees, alone at 25); these now get a vertex at the fin's
    root as the plain ones do (`_tee_layouts`). Before, they had none: the fin's root vortex passed near a collocation
    point of the tail, and the results were near-singular: NaN at 15 degrees, and at 25 a side force of 0.036 at alpha 5
    (0.0004 at 0.65 and 0.75), with a mirror image that differed in lift by a factor of 2.
    """
    op = asb.OperatingPoint(velocity=40, alpha_deg=5)
    airfoil = asb.Airfoil("naca0010")
    z_tip = 0.5 * np.tan(np.radians(dihedral_deg))

    def aero(y_fin):
        tail = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, z], chord=0.5, airfoil=airfoil) for y, z in ((0, 0), (0.5, 0), (1, z_tip))])
        z_root = (abs(y_fin) - 0.5) * 2 * z_tip
        fin = asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, y_fin, z_root], chord=0.5, airfoil=airfoil), asb.WingXSec(xyz_le=[0.15, y_fin, z_root + 0.6], chord=0.35, airfoil=airfoil)])
        return asb.AeroBuildup(asb.Airplane(wings=[tail, fin], xyz_ref=[0.125, 0, 0], s_ref=1.0, c_ref=0.5, b_ref=2.0), op).run()

    right, left = aero(0.7), aero(-0.7)
    for key, sign in (("CL", 1), ("CD", 1), ("CY", -1), ("Cl", -1), ("Cn", -1)):
        assert np.isfinite(right[key])
        assert left[key] == pytest.approx(sign * right[key], rel=1e-12, abs=1e-14)
    assert abs(right["CY"]) < 1e-3


def test_twin_fins_on_a_tail_with_dihedral_are_symmetric():
    """Twin fins at +-0.5 on a tail with 5 degrees of dihedral, at beta 0: no roll (before, Cl -6.0e-4)."""
    aero = asb.AeroBuildup(_dihedral_tail_and_fins(5.0, [0.5, -0.5]), asb.OperatingPoint(velocity=40, alpha_deg=5)).run()
    assert aero["Cl"] == pytest.approx(0, abs=1e-12)


##### An added velocity, such as the slipstream of a propeller


def get_loads(aero: dict) -> np.ndarray:
    return np.concatenate([np.ravel(aero["F_g"]), np.ravel(aero["M_g"])])


def uniform(velocity):
    return lambda points: np.ones_like(points) * velocity


@pytest.mark.parametrize("scale", [1e-3, 1e3])
def test_coefficients_of_a_wing_do_not_depend_on_its_size(scale):
    """
    A flat tapered wing, scaled by 1e-3 and 1e3, with sections of slope 2 pi and no drag (which the Reynolds number does
    not change): the same coefficients. The trailing vortices of the wake (`trefftz_wake._trailing_velocity`) had a core
    of 1e-8 m on |r| - x, which is about d^2 / (2 x) behind their start: in effect 1e-4 m wide 1 m behind it, whatever the
    size. This wing was 6.8e-6 off at 1e-3, and is 9e-9 off now, by the core of 1e-8 m itself. (Wings with dihedral, or
    in sideslip, still depend on their size by more: a known fault.)
    """
    airfoil = asb.Airfoil("naca0010")

    def thin(airfoil, *, alpha_deg, Re, mach, **inputs):
        return {"CL": 2 * np.pi * np.radians(alpha_deg), "CD": 0 * alpha_deg, "CM": 0 * alpha_deg}

    def coefficients(k):
        def wing(rows, symmetric=True):
            return asb.Wing(symmetric=symmetric, xsecs=[asb.WingXSec(xyz_le=[k * x, k * y, k * z], chord=k * c, airfoil=airfoil) for x, y, z, c in rows])

        airplane = asb.Airplane(
            wings=[wing([(0, 0, 0, 1), (0.1, 4, 0, 0.6)])],
            xyz_ref=[0.25 * k, 0, 0], s_ref=8 * k**2, c_ref=k, b_ref=8 * k,
        )
        aero = asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=30, alpha_deg=4), section_model=thin).run()
        return [aero[key] for key in ("CL", "CD", "Cm")]

    assert coefficients(scale) == pytest.approx(coefficients(1.0), rel=5e-8)


def test_a_tail_of_almost_no_span_has_a_limit():
    """
    A wing, and a tail with a fin on it whose semispan goes to zero: the results have a limit, down to 1e-6 of its chord.
    (The wake's trailing vortices cancelled in rounding: CL 1e38 at 1e-6, NaN at 1e-7; `trefftz_wake._trailing_velocity`.)
    Below, its vortices lie within their core of 1e-8 m. At exactly 0, the tail has no span, a clear error. (The limit is
    not the airplane without the tail: the fin keeps its junction, and its CY is 2.5% off; a known fault.)
    """
    airfoil = asb.Airfoil("naca0010")
    op = asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=3)

    def wing(rows, symmetric=True):
        return asb.Wing(symmetric=symmetric, xsecs=[asb.WingXSec(xyz_le=[x, y, z], chord=c, airfoil=airfoil) for x, y, z, c in rows])

    def aero(*tail):
        airplane = asb.Airplane(wings=[wing([(0, 0, 0, 1), (0.1, 4, 0.2, 0.6)]), *tail, wing([(3.9, 0, 0, 0.6), (4.2, 0, 0.8, 0.4)], symmetric=False)])
        return asb.AeroBuildup(airplane, op).run()

    limit = aero(wing([(4, 0, 0, 0.5), (4, 1e-6, 0, 0.5)]))
    for semispan in (1e-4, 1e-5):
        with_tail = aero(wing([(4, 0, 0, 0.5), (4, semispan, 0, 0.5)]))
        for key in ("CL", "CD", "CY", "Cm"):
            assert with_tail[key] == pytest.approx(limit[key], rel=1e-3), (semispan, key)
    with pytest.raises(ValueError, match="has no span"):
        aero(wing([(4, 0, 0, 0.5), (4, 0, 0, 0.5)]))


def test_short_fin_on_a_tail_with_dihedral():
    """
    A central fin of height h on a tail with 5 degrees of dihedral, in sideslip: its side force goes to zero with h. Its
    3D factor in the group is the ratio of its load there to its load alone, for a flow along its normal (`trefftz_wake.
    _Wake`, `F_ratios`); the tail's load from that flow (through its dihedral) went on into the fin, of order h against
    the fin's own of order h^2, so the ratio went as 1 / h with the sign of the dihedral, and the fin's factor below 0:
    NaN for the two shorter fins here.
    """
    op = asb.OperatingPoint(velocity=40, alpha_deg=2, beta_deg=5)
    airfoil = asb.Airfoil("naca0010")
    slope = np.tan(np.radians(5.0))
    tail = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, y * slope], chord=0.5, airfoil=airfoil) for y in (0, 1)])

    def side_force(*fins):
        airplane = asb.Airplane(wings=[tail, *fins], xyz_ref=[0.125, 0, 0], s_ref=1.0, c_ref=0.5, b_ref=2.0)
        return asb.AeroBuildup(airplane, op).run()["CY"]

    alone = side_force()
    fin_side_forces = [
        side_force(asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, 0, 0], chord=0.5, airfoil=airfoil), asb.WingXSec(xyz_le=[0.25 * h, 0, h], chord=0.35, airfoil=airfoil)])) - alone
        for h in (0.1, 0.02, 0.005)
    ]
    assert np.all(np.isfinite(fin_side_forces))
    assert fin_side_forces[0] < fin_side_forces[1] < fin_side_forces[2] < 0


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
    The field of a rotation, `omega x (r - xyz_ref)`, gives each strip the angles and speed of the rotation rates, also at
    its three-quarter chord point and on its trailing legs, and so the same loads, except for those that follow the wind
    without the rotation: the Reynolds and Mach numbers, which an airfoil of thin-airfoil theory and an incompressible
    fluid leave out here, the direction of the induced drag, which follows the field but not the rates, and the drag on
    the strips' moments, which only the rotation gives (along each strip's flow). The
    circulations, and so the induced drag of the wake, are the same to rounding. The loads differ by the friction of the strips' drag in spanwise flow,
    0.148 Re^-0.2, whose Reynolds number follows the field (4.6e-7 of the largest load; 0 with the Reynolds number of the
    freestream there).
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
    # The rotation also gives each strip's moment (here the camber moment of the rotation itself) its drag, which the
    # field does not: a force along the strip's local flow u, at the strip
    velocity_g = np.array(
        asb.OperatingPoint(**state).convert_axes(-20, 0, 0, from_axes="wind", to_axes="geometry")
    )
    for wing, expected_wing in zip(
        aero["wing_aero_components"], expected["wing_aero_components"]
    ):  # Without the induced drag
        moment_drag = []
        for (force, xyz), (expected_force, _) in zip(wing._sectional_loads, expected_wing._sectional_loads):
            u = velocity_g + np.cross(xyz, -rotation)
            u = u / np.linalg.norm(u)
            moment_drag.append((np.array(expected_force) - np.array(force)) @ u * u)
        moment_drag = np.array(moment_drag)
        assert np.max(np.abs(moment_drag)) > 1e-6 * np.max(np.abs(expected_wing.F_g))  # Beyond the tolerance below
        for key, tolerance, added in (
            ("F_g", 1e-6, np.sum(moment_drag, axis=0)),
            ("M_g", 1e-6, np.sum(np.cross(wing.strip_positions, moment_drag), axis=0)),
            ("strip_circulations", 1e-12, 0),
        ):
            value, expected_value = (
                np.array(getattr(wing, key)) + added,
                np.array(getattr(expected_wing, key)),
            )
            assert value == pytest.approx(
                expected_value, rel=tolerance, abs=tolerance * np.max(np.abs(expected_value))
            )
    assert aero["D_induced"] == pytest.approx(expected["D_induced"], rel=1e-12)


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
        with jax_in_double_precision():
            jacobian = np.asarray(
                jax.jit(jax.jacfwd(lambda x: run(list(x))))(jax.numpy.array(x))
            )

    step = 1e-6
    differences = np.stack(
        [(run(x + step * e) - run(x - step * e)) / (2 * step) for e in np.eye(len(x))],
        axis=1,
    )
    assert jacobian == pytest.approx(differences, rel=1e-5, abs=1e-8)


@pytest.mark.xfail(
    strict=True,
    reason="The slipstream raises this wing's CL by 12.1% (5.0: 5.0%; LiftingLine 11.9%, VortexLatticeMethod 14.9%), "
    "but lowers the lift of the other side's tip by 4.9% (its strips by 2.6 to 8.9%), where LiftingLine and "
    "VortexLatticeMethod raise it by 0.2% and 0.9%, and the test allows 1%. It is the swirl (alone: -4.4%, the VLM "
    "+1.1%): the loads opposite on both sides keep each strip's own response, paired with its mirror image, and the "
    "lifting line spreads incidences, not normal velocities (lanes15/field15/design.md)",
)
def test_wing_in_a_slipstream():
    """
    A propeller's slipstream raises the lift of the wing behind it, and leaves that of the tip of the other side. In it,
    the swirl adds lift on one side of the propeller's axis and takes it away on the other. (Here, near static thrust,
    the raise of lift is between those of `LiftingLine` and `VortexLatticeMethod`.)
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
        a["wing_aero_components"][0].strip_F_g[:, 2]
        for a in (aero, without)
    ]
    y = aero["wing_aero_components"][0].strip_positions[:, 1]
    in_stream = np.abs(y - 0.4) < 0.15
    assert np.sum(lift[in_stream]) > 1.2 * np.sum(lift_without[in_stream])
    assert np.max(lift[in_stream]) > 5 * np.max(lift_without[in_stream])  # Of the swirl
    assert lift[y < -0.6] == pytest.approx(lift_without[y < -0.6], rel=0.01)


def test_swirl_of_counter_rotating_propellers_lowers_the_drag():
    """
    Behind two counter-rotating propellers inboard, the wing recovers part of their swirl, so the swirl lowers the drag
    (VortexLatticeMethod: CD -0.0147, LiftingLine -0.0079; here -0.0061). The swirl's loads are narrow, and a narrow
    load keeps a positive weight in the lifting line's response at every lift slope. (Before, that weight was
    1 - kappa F / F_2pi, negative above a lift slope of 2 pi, and the swirl raised the drag by 0.0049.)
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

    def slipstreams(senses: tuple[str, str]) -> list:
        propellers = [
            asb.Propeller.from_diameter_and_pitch(diameter=0.3, pitch=0.2, xyz_c=[-0.15, y, 0], rotation=sense)
            for y, sense in zip([0.3, -0.3], senses)
        ]
        results = asb.BladeElementMomentum(propeller=propellers[0], op_point=op_point, rpm=6000).run()
        return [asb.PropellerSlipstream(propeller, op_point, results) for propeller in propellers]

    turning, reversed_ = slipstreams(("right", "left")), slipstreams(("left", "right"))
    with_swirl = lambda points: sum(slipstream(points) for slipstream in turning)
    # The two senses of rotation have the same axial and radial velocities and opposite swirl
    without_swirl = lambda points: sum(slipstream(points) for slipstream in turning + reversed_) / 2
    CD_with, CD_without = [
        asb.AeroBuildup(airplane, op_point, added_velocity=field).run()["CD"] for field in (with_swirl, without_swirl)
    ]
    assert CD_with < CD_without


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
        request.getfixturevalue("jax_with_double_precision")
        leaves, structure = jax.tree.flatten(analysis)
        results = jax.tree.unflatten(structure, [jax.numpy.asarray(x) for x in leaves]).run()
    for k in ("CL", "CY", "Cl", "Cm", "Cn", "CD"):
        assert float(results[k]) == pytest.approx(float(expected[k]), rel=1e-12, abs=1e-15), k


def _side_by_side_fins(gap: float) -> asb.Airplane:
    """Two separate fins (chord 0.5, height 1) at y = +-gap / 2."""
    af = asb.Airfoil("naca0010")
    fins = [
        asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=0.5, airfoil=af), asb.WingXSec(xyz_le=[0, y, 1], chord=0.5, airfoil=af)])
        for y in (gap / 2, -gap / 2)
    ]
    return asb.Airplane(wings=fins, s_ref=1, c_ref=0.5, b_ref=1)


def test_fins_side_by_side_through_zero_gap():
    """
    Two fins that nearly coincide act as one plate: smooth through a gap of 0, from either side, with the side force of
    one fin (as in a vortex lattice). (Their lifting-line matrix had a mode whose eigenvalue went as the gap squared:
    1.5e20 N of drag at a gap of 0.6% of the chord.)
    """
    op = asb.OperatingPoint(velocity=50, alpha_deg=4, beta_deg=3)
    gaps = [-3e-3, -1e-3, 0.0, 1e-3, 3e-3]
    results = [asb.AeroBuildup(_side_by_side_fins(g), op).run() for g in gaps]
    D0, Y0 = float(results[2]["D"]), float(results[2]["Y"])
    for g, r in zip(gaps, results):
        # Changes that scale with the gap: under 0.5% per 1% of the chord
        assert float(r["D"]) == pytest.approx(D0, rel=0.5 * abs(g) / 0.005 + 1e-12), g
        assert float(r["Y"]) == pytest.approx(Y0, rel=0.5 * abs(g) / 0.005 + 1e-12), g
    one = asb.AeroBuildup(asb.Airplane(wings=_side_by_side_fins(0.0).wings[:1], s_ref=1, c_ref=0.5, b_ref=1), op).run()
    apart = asb.AeroBuildup(_side_by_side_fins(2.0), op).run()
    assert Y0 == pytest.approx(float(one["Y"]), rel=0.05)
    assert abs(Y0) < 0.6 * abs(float(apart["Y"]))


def test_fins_side_by_side_through_the_edge_of_their_junction():
    """
    Where the junction's weight of two fins side by side goes to 0 (at 2% of the chord), they fall into two groups,
    which see each other by section 3: scanned one-sidedly across that edge, no step. (coinc21's rule for stacked sheets
    kept its term on each panel's own column at weight 0, so the other sheet counted twice there: D jumped by 5.5%, from
    9.131 to 9.658 N, within 1e-4 of the chord.)
    """
    op = asb.OperatingPoint(velocity=50, alpha_deg=4, beta_deg=3)
    D = [float(asb.AeroBuildup(_side_by_side_fins(0.0096 + 5e-5 * k), op).run()["D"]) for k in range(13)]  # Steps of 1e-4 c
    assert all(d == d for d in D)
    assert max(abs(b - a) for a, b in zip(D, D[1:])) < 0.01 * D[0]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Known fault, an accepted exception (Peter, 2026-12-30): two exactly vertical fins whose roots are within 0.8% "
    "of a chord of each other don't pair at exactly 0 degrees of splay, where `Wing._span_sign()` breaks a tie (rootgap32 "
    "section 1): CY and Cl 7% off, Cn -0.0025 against +2.2e-5 at 1e-9 degrees, whose limits from both sides agree",
)
def test_fins_side_by_side_at_exactly_zero_splay():
    """
    Two fins (chord 0.5, height 1) whose roots are 0.8% of a chord apart, splayed by 0 and by 1e-9 degrees either way:
    the same results, as for fins 4% of a chord apart.
    """
    af = asb.Airfoil("naca0010")
    op = asb.OperatingPoint(velocity=40, alpha_deg=4, beta_deg=3)

    def run(splay_deg):
        t = np.tan(np.radians(splay_deg))
        fins = [
            asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, s * 0.002, 0], chord=0.5, airfoil=af), asb.WingXSec(xyz_le=[0, s * (0.002 + t), 1], chord=0.5, airfoil=af)])
            for s in (1, -1)
        ]
        return asb.AeroBuildup(asb.Airplane(wings=fins, xyz_ref=[0.125, 0, 0], s_ref=1, c_ref=0.5, b_ref=1), op).run()

    exact, (right, left) = run(0.0), (run(1e-9), run(-1e-9))
    for k in ("CY", "Cl", "Cn"):
        assert float(right[k]) == pytest.approx(float(left[k]), rel=1e-6, abs=1e-9), k
        assert float(exact[k]) == pytest.approx(float(right[k]), rel=1e-6, abs=1e-9), k


def test_staggered_close_sheets_against_a_converged_vortex_lattice():
    """
    Fins 1% of the chord apart, one staggered by x (lane sheetA29, sheet27's N1a): where the bound leg of one passed the
    other's 3/4-chord point, its wash there grew as 1 / distance (to 25 times the fin's own 2D term), the fin's 3D factor
    became negative and its power 0.2 NaN, from x = 0.17 to 0.36. As the plate of its chordwise load there
    (`_near_bound`): finite, and the side force within 6% of a vortex lattice converged along the chord (20 x 100 and
    20 x 200 panels per fin agree to 5e-5: -0.07441 at x = 0.2, -0.07710 at x = 0.3).
    """
    af = asb.Airfoil("naca0010")
    fin = lambda x, y: asb.Wing(xsecs=[asb.WingXSec(xyz_le=[x, y, z], chord=0.5, airfoil=af) for z in (0, 1)])
    op = asb.OperatingPoint(velocity=40, alpha_deg=4, beta_deg=3)
    for x, CY_lattice in ((0.2, -0.07441), (0.3, -0.07710)):
        airplane = asb.Airplane(wings=[fin(x, 0.0025), fin(0, -0.0025)], xyz_ref=[0.125, 0, 0], s_ref=1, c_ref=0.5, b_ref=1)
        results = asb.AeroBuildup(airplane, op).run()
        assert all(float(results[key]) == float(results[key]) for key in ("CL", "CD", "CY", "Cn"))
        assert float(results["CY"]) == pytest.approx(CY_lattice, rel=0.06)


def test_close_sheets_whose_lattices_are_not_aligned_are_finite():
    """
    Another wing's trailing vortex within much less than a panel's width of a collocation point (lane sheetA28, sheet27's
    N1b-d): fins 1% of the chord apart at different heights, a fin whose root is within half a percent of the tail's span
    of the tail's tip, and twin fins at the tail's tips. The trailing line passed the point by 0.003-0.006 m and the
    group's 3D factor became negative (NaN, of its power 0.2), or the point vortex in the Trefftz plane gave a negative
    drag; as continuous sheets there (`_near_trailing`, in the lifting-line solve and in the Trefftz plane), finite.
    """
    import math

    af = asb.Airfoil("naca0010")
    wing = lambda points, chords, symmetric=False: asb.Wing(
        symmetric=symmetric, xsecs=[asb.WingXSec(xyz_le=q, chord=c, airfoil=af) for q, c in zip(points, chords)]
    )
    op, op_tail = asb.OperatingPoint(velocity=40, alpha_deg=4, beta_deg=3), asb.OperatingPoint(velocity=20, alpha_deg=3, beta_deg=4)
    airplanes = [
        asb.Airplane(wings=[wing([[0, 0.0025, z], [0, 0.0025, z + 1]], [0.5, 0.5]), wing([[0, -0.0025, 0], [0, -0.0025, 1]], [0.5, 0.5])], s_ref=1, c_ref=0.5, b_ref=1)
        for z in (0.0125, 0.325, 0.5)
    ]
    for y in (1.19425, 1.1975):  # (At 1.19425 the fin's root vortex passed the tail's point in the Trefftz plane: CD -1.79)
        airplanes.append(
            asb.Airplane(
                wings=[
                    wing([[0, 0, 0], [0.1, 4, 0.2]], [1.0, 0.6], symmetric=True),
                    wing([[4, 0, 0.3], [4.2, 1.2, 0.3]], [0.5, 0.3], symmetric=True),
                    wing([[4, y, 0.3], [4.3, y, 1.2]], [0.5, 0.3]),
                ],
                xyz_ref=[0.3, 0, 0], s_ref=6.4, c_ref=0.8, b_ref=8,
            )
        )
    tail_fin = lambda y: wing([[0, y, 0], [0.15, y, 0.6]], [0.5, 0.35])
    airplanes.append(asb.Airplane(wings=[wing([[0, 0, 0], [0, 1, 0]], [0.5, 0.5], symmetric=True), tail_fin(0.998177), tail_fin(-0.998177)], s_ref=1, c_ref=0.5, b_ref=2))
    for k, airplane in enumerate(airplanes):
        results = asb.AeroBuildup(airplane, op_tail if k in (3, 4) else op).run()
        for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
            assert math.isfinite(float(results[key])), (k, key)
        assert 0 < float(results["CD"]) < 0.05


def test_parallel_fins_end_to_end_across_the_plane_are_no_halves():
    """
    Two fins 1% of the chord apart across y = 0, one's root 0.3-0.8% of the chord below the other's tip (lane nan33): both
    ends lie on the plane and on each other, and the fins' mean y are opposite, but neither runs as the other's mirror
    image does, so they are no halves of one wing. Paired as halves, their right side's mean normal was 0, and the pair's
    lift ratio 0 / 0 (NaN at 0.992-0.997).
    """
    import math

    af = asb.Airfoil("naca0010")
    fin = lambda y, z: asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, y, z + dz], chord=0.5, airfoil=af) for dz in (0, 1)])
    op = asb.OperatingPoint(velocity=40, alpha_deg=4, beta_deg=3)
    CY = []
    for z in (0.99, 0.993, 0.997):
        results = asb.AeroBuildup(asb.Airplane(wings=[fin(0.0025, z), fin(-0.0025, 0.0)], s_ref=1, c_ref=0.5, b_ref=1), op).run()
        for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
            assert math.isfinite(float(results[key])), (z, key)
        CY.append(float(results["CY"]))
    assert max(abs(c - CY[0]) for c in CY) < 0.1 * abs(CY[0])


def test_biplane_against_a_converged_vortex_lattice():
    """
    Two stacked rectangles (aspect ratio 8, chord 1) a quarter chord apart: each sees the other's bound vorticity as a
    continuous flat plate (`trefftz_wake._plate_wash`). Reference: the vortex lattice at 12 x 6, 24 x 12 and 48 x 24
    panels, CL 0.19794, 0.19860, 0.19874 (converged within 0.1%). The 3 point vortices with their 0.02-chord core gave
    0.2017 (+1.5%), and 0.41 at a gap of 0, above a lone wing's 0.316; the plate's limit is one plate's.
    """
    af = asb.Airfoil("naca0010")
    wing = lambda z, name: asb.Wing(
        name=name, symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 0, z], chord=1, airfoil=af), asb.WingXSec(xyz_le=[0, 4, z], chord=1, airfoil=af)]
    )
    op = asb.OperatingPoint(velocity=25, alpha_deg=4)
    CL = lambda gap: float(asb.AeroBuildup(asb.Airplane(wings=[wing(0, "lower"), wing(gap, "upper")], s_ref=16, c_ref=1, b_ref=8), op, model_size="xsmall").run()["CL"])
    assert CL(0.25) == pytest.approx(0.19874, rel=0.02)
    lone = float(asb.AeroBuildup(asb.Airplane(wings=[wing(0, "lone")], s_ref=8, c_ref=1, b_ref=8), op, model_size="xsmall").run()["CL"])
    assert CL(0.0) == pytest.approx(lone / 2, rel=0.02)  # One plate


def test_halves_through_each_others_plane_beyond_their_ends():
    """
    A wing drawn as two half-wings with a root gap: each half's strips cross the other's plane beyond that half's root,
    where there is no sheet, so the plate field (`trefftz_wake._plate_wash`) is smooth there: one-sided slopes agree as
    both halves' dihedral passes 0 and as the left half moves through the right one's plane. (With the end factor
    interpolated along the chord, the sheet's kink went on beyond its ends: CL's slope was -0.00028 and +0.00029 per
    degree on both sides of 0, and -0.0245 and +0.0245 per m.)
    """
    import math

    af = asb.Airfoil("naca0010")
    op = asb.OperatingPoint(velocity=40, alpha_deg=4)

    def CL(z_left=0.0, dihedral=0.0, gap=0.1):
        t = math.tan(math.radians(dihedral))
        right = asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, gap, 0], chord=0.5, airfoil=af), asb.WingXSec(xyz_le=[0.05, 1.2, (1.2 - gap) * t], chord=0.3, airfoil=af)])
        left = asb.Wing(
            xsecs=[asb.WingXSec(xyz_le=[0.05, -1.2, z_left + (1.2 - gap) * t], chord=0.3, airfoil=af), asb.WingXSec(xyz_le=[0, -gap, z_left], chord=0.5, airfoil=af)]
        )
        airplane = asb.Airplane(wings=[right, left], xyz_ref=[0.125, 0, 0], s_ref=1.0, c_ref=0.5, b_ref=2.4)
        return float(asb.AeroBuildup(airplane, op).run()["CL"])

    h = 1e-4
    for key, bound in (("dihedral", 1e-4), ("z_left", 2e-3)):
        at_0, up, down = CL(), CL(**{key: h}), CL(**{key: -h})
        assert abs((up - at_0) / h - (at_0 - down) / h) < bound, key


def test_t_tails_root_through_a_fin_strips_point():
    """
    A fin and a swept T-tail whose root moves up it: at z = 0.5 + sqrt(3) / 6 (a Gauss point) the tailplane's plane passes
    through a fin strip's points, which lie on the line of both tail halves' root edges. There the end factor changes
    within the point's distance from that plane, as a step of height s_x, and with it interpolated along the chord CY
    jumped by 1.46e-3 (2.4%): it is integrated exactly (`trefftz_wake._plate_wash`), and the tail sheet's chordwise jump
    is taken over the fin strip's span, so the coefficients are smooth there.
    """
    af = asb.Airfoil("naca0010")
    op = asb.OperatingPoint(velocity=40, alpha_deg=4, beta_deg=3)

    def coefficients(z):
        fin = asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, 0, 0], chord=0.5, airfoil=af), asb.WingXSec(xyz_le=[0.1, 0, 1], chord=0.4, airfoil=af)])
        tail = asb.Wing(
            symmetric=True,
            xsecs=[asb.WingXSec(xyz_le=[0.1 * z, 0, z], chord=0.4, airfoil=af), asb.WingXSec(xyz_le=[0.1 * z + 0.1, 1, z], chord=0.3, airfoil=af)],
        )
        airplane = asb.Airplane(wings=[fin, tail], xyz_ref=[0.125, 0, 0], s_ref=1.0, c_ref=0.5, b_ref=2.0)
        r = asb.AeroBuildup(airplane, op).run()
        return [float(r[k]) for k in ("CY", "CD", "Cl")]

    z = 0.5 + 3**0.5 / 6
    below, above = coefficients(z - 1e-8), coefficients(z + 1e-8)

    def slope_change(h):
        at_0, up, down = coefficients(z), coefficients(z + h), coefficients(z - h)
        return [abs((u - a) - (a - d)) / h for u, a, d in zip(up, at_0, down)]

    coarse, fine = slope_change(1e-4), slope_change(1e-5)
    for k in range(3):
        assert abs(above[k] - below[k]) < 1e-8, k  # (CY's slope there is about 0.1 per m)
        assert fine[k] < 0.5 * coarse[k], k  # C1: the change of slope falls with h (at a kink it stays)


def test_plate_field_near_a_tip_against_a_dense_discretization():
    """
    The plate field (`trefftz_wake._plate_wash`) near a swept plate's tip, beyond it, inside it and off its plane, against
    20,000 exact finite legs along the chord with Birnbaum's load: within 0.5% (the rule along the chord is good to
    about 1e-3 there). With the end factor interpolated through 3 chord points it was 2% to 10 times off at these points,
    where it changes within the point's distance from the side edge.
    """
    import numpy as onp

    from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels import (
        trefftz_wake as tw,
    )

    left, right, chord = onp.zeros(3), onp.array([2 * 3**-0.5, 2.0, 0.0]), 0.5  # Swept 30 degrees
    normal = onp.array([0.3, 0.5, 1.0]) / onp.linalg.norm([0.3, 0.5, 1.0])
    s = (right - left) / onp.linalg.norm(right - left)
    frames = tw._plate_frames(left[None], right[None], onp.array([chord]))
    M = 20000
    theta = (onp.arange(M) + 0.5) * onp.pi / M
    stations = ((1 - onp.cos(theta)) / 2 - 0.25)[:, None] * chord * onp.array([1.0, 0, 0])
    for x, beyond, off in ((0.1, 0.02, 0.02), (0.5, 0.005, 0.005), (0.75, -0.05, 0.05), (0.5, 0.02, 0.1), (0.98, 0.1, 0.0)):
        p = right + (x - 0.25) * chord * onp.array([1.0, 0, 0]) + beyond * chord * s + off * chord * onp.array([0, 0, 1.0])
        field = float(tw._plate_wash([onp.array([c]) for c in p], [onp.array([c]) for c in left], onp.array([chord]), frames, [onp.array([c]) for c in normal])[0])
        legs = tw._bound_velocity(p[None], left[None] + stations, right[None] + stations, 0.0, normal[None])
        dense = float(onp.asarray(legs)[0] @ ((1 + onp.cos(theta)) / M))
        assert field == pytest.approx(dense, rel=5e-3), (x, beyond, off)


def test_plate_field_in_a_strip_across_the_plate_smooth_through_its_trailing_edge_station():
    """
    A point of a strip that a plate's plane crosses, off that plane, moving along the chord through the plate's trailing
    edge station (as a fin's aft chord point does under a T-tail's tailplane): the plate field (`trefftz_wake._plate_wash`)
    is C1 there. The sheet's chordwise jump, taken over the strip's span, had the size sqrt((1 - X) / X) of the jump on the
    plate itself, whose slope is infinite at the trailing edge: one-sided slopes there grew as 1 / sqrt(h).
    """
    import numpy as onp

    from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels import (
        trefftz_wake as tw,
    )

    left, right, chord = onp.zeros(3), onp.array([0.0, 1.0, 0.0]), 0.4
    normal = onp.array([1.0, 0.3, 0.0]) / onp.linalg.norm([1.0, 0.3, 0.0])  # (With a part along the chord)
    frames = tw._plate_frames(left[None], right[None], onp.array([chord]))
    ends = [[onp.array([0.0]), onp.array([0.0]), onp.array([z])] for z in (-0.03, 0.03)]  # The strip, across the plane

    def field(dx):
        p = onp.array([0.75 * chord + dx, 0.5, 0.01])  # At the trailing edge's station for dx = 0, 0.01 above the plane
        return float(tw._plate_wash([onp.array([c]) for c in p], [onp.array([c]) for c in left], onp.array([chord]), frames, [onp.array([c]) for c in normal], ends)[0])

    def slope_change(h):
        return abs((field(h) - field(0.0)) - (field(0.0) - field(-h))) / h

    assert slope_change(1e-6) < 0.1 * slope_change(1e-4)  # (At a kink it stays, at a cusp it grows)


def test_plate_field_on_a_side_edges_line_off_the_chord_in_its_plane():
    """
    Points in a swept plate's plane on its tip's side edge line, ahead of its leading edge and behind its trailing edge (as
    a coplanar canard's tip chord line passes a wing's strip point): the plate field (`trefftz_wake._plate_wash`) against
    20,000 exact finite legs along the chord, within 0.5%, and C1 across the line. With the rule along the chord spanning
    down to the edge's line itself (where Q on the chord stays at least the squared distance from it), it was 10-22% off
    there, and its one-sided slopes across the line were +-30 to +-1.6e6 per unit b / c, against 0.03 to 3.3.
    """
    import numpy as onp

    from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels import (
        trefftz_wake as tw,
    )

    left, right, chord = onp.zeros(3), onp.array([2 * 3**-0.5, 2.0, 0.0]), 0.5  # Swept 30 degrees
    normal = onp.array([0.0, 0.0, 1.0])
    frames = tw._plate_frames(left[None], right[None], onp.array([chord]))
    M = 20000
    theta = (onp.arange(M) + 0.5) * onp.pi / M
    stations = ((1 - onp.cos(theta)) / 2 - 0.25)[:, None] * chord * onp.array([1.0, 0, 0])

    def point(x, b):  # At the tip's chord station x, b chords outboard of the tip
        return right + (x - 0.25) * chord * onp.array([1.0, 0, 0]) + b * chord * onp.array([0, 1.0, 0])

    def field(x, b):
        p = point(x, b)
        return float(tw._plate_wash([onp.array([c]) for c in p], [onp.array([c]) for c in left], onp.array([chord]), frames, [onp.array([c]) for c in normal])[0])

    def slope_change(x, h):
        return abs((field(x, h) - field(x, 0.0)) - (field(x, 0.0) - field(x, -h))) / h

    for x in (-0.2, 1.05, 2.0):
        legs = tw._bound_velocity(point(x, 0.0)[None], left[None] + stations, right[None] + stations, 0.0, normal[None])
        dense = float(onp.asarray(legs)[0] @ ((1 + onp.cos(theta)) / M))
        assert field(x, 0.0) == pytest.approx(dense, rel=5e-3), x
        assert slope_change(x, 1e-6) < 0.1 * slope_change(x, 1e-4), x  # (At a kink it stays, at a cusp it grows)


def test_plate_field_of_far_apart_wings_is_exact(monkeypatch):
    """
    A wing and a V-tail five wing chords behind it (Feather's layout): the plate field between them is exact to rounding
    (`trefftz_wake._plate_wash_far`, the Gauss rule of Birnbaum's load), so AeroBuildup's coefficients stay the same when
    the near form's rule (`_END_NODES` Lorentzians in ln l) is refined from 8 to 32 nodes. With that rule for these pairs
    too, it spanned the side edges' whole lines, and Cm moved by 3.5e-5 of itself (Feather's start: 1.7e-5).
    """
    import numpy as onp

    from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels import (
        trefftz_wake as tw,
    )

    af = asb.Airfoil("naca0010")
    wing = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=af), asb.WingXSec(xyz_le=[0.02, 1.25, 0.05], chord=0.12, airfoil=af)])
    tail = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[1, 0, 0.05], chord=0.1, airfoil=af), asb.WingXSec(xyz_le=[1.04, 0.25, 0.23], chord=0.07, airfoil=af)])
    airplane = asb.Airplane(wings=[wing, tail], xyz_ref=[0.06, 0, 0], s_ref=0.4, c_ref=0.2, b_ref=2.5)
    op = asb.OperatingPoint(velocity=10, alpha_deg=3, beta_deg=2)

    def coefficients():
        aero = asb.AeroBuildup(airplane, op).run()
        return onp.array([float(aero[k]) for k in ("CL", "CY", "Cl", "Cm", "Cn")])

    coarse = coefficients()
    monkeypatch.setattr(tw, "_END_NODES", 32)
    assert coefficients() == pytest.approx(coarse, rel=1e-7, abs=1e-9)


def test_plate_field_of_far_apart_wings_in_one_call(monkeypatch):
    """
    The far form of the plate field (`trefftz_wake._plate_wash_far`) runs once per wake, for all its far pairs, at the
    most nodes that one of them takes: each pair's own count gives its field to rounding already, so more nodes move it
    only below that, and the coefficients stay the same to rounding with twice as many for every pair. (One call per
    count, up to 16, cost a NumPy call of AeroBuildup up to 14%.)
    """
    import numpy as onp

    from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels import (
        trefftz_wake as tw,
    )

    af = asb.Airfoil("naca0010")
    wing = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=af), asb.WingXSec(xyz_le=[0.02, 1.25, 0.05], chord=0.12, airfoil=af)])
    tail = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[1, 0, 0.05], chord=0.1, airfoil=af), asb.WingXSec(xyz_le=[1.04, 0.25, 0.23], chord=0.07, airfoil=af)])
    airplane = asb.Airplane(wings=[wing, tail], xyz_ref=[0.06, 0, 0], s_ref=0.4, c_ref=0.2, b_ref=2.5)
    op = asb.OperatingPoint(velocity=10, alpha_deg=3, beta_deg=2)
    original, counts = tw._plate_wash_far, []

    def coefficients():
        aero = asb.AeroBuildup(airplane, op).run()
        return onp.array([float(aero[k]) for k in ("CL", "CY", "Cl", "Cm", "Cn")])

    def counted(*args, K, **kwargs):
        counts.append(K)
        return original(*args, K=K, **kwargs)

    monkeypatch.setattr(tw, "_plate_wash_far", counted)
    merged = coefficients()
    assert len(counts) == 1
    monkeypatch.setattr(tw, "_plate_wash_far", lambda *args, K, **kwargs: original(*args, K=2 * tw._FAR_NODES, **kwargs))
    assert coefficients() == pytest.approx(merged, rel=1e-12, abs=1e-15)


def test_outer_panel_beyond_an_inner_wings_tip_against_a_vortex_lattice():
    """
    An outer panel drawn as its own symmetric `Wing` beyond an inner wing's tip, in its plane, with a gap between both:
    the inner wing lies in the outer one's root gap, on its bridge, which induces nothing on other wings (it stands for
    lift carried across the gap). Reference: the vortex lattice at 24 x 8 panels, CL 0.36701, 0.34471 and 0.33310 at gaps
    of 0.1, 0.4 and 1 chord. (With the bridge's plate field, CL was 0.184 to 0.197, below the inner wing's alone; with the
    old cored point vortices, 0.546 to 0.482.)
    """
    af = asb.Airfoil("naca0010")
    op = asb.OperatingPoint(velocity=40, alpha_deg=4)

    def CL(gap):
        inner = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 0, 0], chord=0.5, airfoil=af), asb.WingXSec(xyz_le=[0, 1, 0], chord=0.5, airfoil=af)])
        outer = asb.Wing(
            symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 1 + gap, 0], chord=0.5, airfoil=af), asb.WingXSec(xyz_le=[0, 1.6 + gap, 0], chord=0.4, airfoil=af)]
        )
        airplane = asb.Airplane(wings=[inner, outer], xyz_ref=[0.125, 0, 0], s_ref=1.0, c_ref=0.5, b_ref=3.2)
        return float(asb.AeroBuildup(airplane, op).run()["CL"])

    for gap_in_chords, vlm in ((0.1, 0.36701), (0.4, 0.34471), (1.0, 0.33310)):
        assert CL(0.5 * gap_in_chords) == pytest.approx(vlm, rel=0.1), gap_in_chords


def test_outer_panel_just_beyond_an_inner_wings_tip():
    """
    The drawing above, with a gap of 2% of the chord, just beyond the band in which both join: the inner wing runs across
    the outer one's root gap, where no body carries the outer one's lift, so its roots are ends (`_gap_cover`), as in a
    vortex lattice: CL 0.39339 at 24 x 8 panels. (With the bridge across the gap, CL was 0.347, and it fell from the
    joined 0.469 within 0.6% of the chord.) And C1 where the outer panel passes through the inner one's plane: the roots'
    trailing sheets end at the roots, not across the gap.
    """
    af = asb.Airfoil("naca0010")
    op = asb.OperatingPoint(velocity=40, alpha_deg=4)

    def CL(gap, z=0.0):
        inner = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 0, 0], chord=0.5, airfoil=af), asb.WingXSec(xyz_le=[0, 1, 0], chord=0.5, airfoil=af)])
        outer = asb.Wing(
            symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 1 + gap, z], chord=0.5, airfoil=af), asb.WingXSec(xyz_le=[0, 1.6 + gap, z], chord=0.4, airfoil=af)]
        )
        airplane = asb.Airplane(wings=[inner, outer], xyz_ref=[0.125, 0, 0], s_ref=1.0, c_ref=0.5, b_ref=3.2)
        return float(asb.AeroBuildup(airplane, op).run()["CL"])

    assert CL(0.01) == pytest.approx(0.39339, rel=0.05)
    h = 1e-5
    at = CL(0.02)
    up, down = (CL(0.02, h) - at) / h, (at - CL(0.02, -h)) / h
    assert abs(up - down) < 1e-3, (up, down)  # (A kink of 0.63 /m had the slopes at -0.31 and +0.31)


def test_vee_through_90_degrees_of_dihedral():
    """
    The halves of a V near 90 degrees of dihedral lie on each other: smooth through 90 degrees, scanned one-sidedly
    (a central difference about 90 is blind to a fault that is even in the dihedral, as it was: 3,166 N at 89.999).
    """
    op = asb.OperatingPoint(velocity=50, alpha_deg=4, beta_deg=3)
    dihedrals = [89.0, 89.9, 89.99, 89.999, 90.0, 90.01]
    results = {d: asb.AeroBuildup(make_vee(4, d), op).run() for d in dihedrals}
    at_90 = results[90.0]
    for d, r in results.items():
        step = abs(d - 90) / 1.0  # In degrees
        assert float(r["D"]) == pytest.approx(float(at_90["D"]), rel=0.02 * step + 1e-9), d
        assert abs(float(r["L"]) - float(at_90["L"])) <= 0.5 * step + 1e-9, d
        assert float(r["Y"]) == pytest.approx(float(at_90["Y"]), rel=0.05 * step + 1e-9), d


def test_vee_of_two_wings_is_the_vee_of_one():
    """
    A V drawn as two wings that meet at their roots is the V drawn as one symmetric wing, also where its tips come within
    the junctions' band of each other: the halves meet where their ends are nearer (`WingStrips._pair_halves`). (By the
    weight of meeting both ways, the V became two stacked fins there: a NaN at a half angle of 0.23 degrees, and D 22.0 N
    at 0.24, against 9.15 drawn as one.)
    """
    import math

    af = asb.Airfoil("naca0010")
    op = asb.OperatingPoint(velocity=50, alpha_deg=4, beta_deg=3)
    fin = lambda y: asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, 0, 0], chord=0.5, airfoil=af), asb.WingXSec(xyz_le=[0, y, 1], chord=0.5, airfoil=af)])
    for half_angle in (1e-8, 0.1, 0.23, 0.25, 1.0, 5.0):
        t = math.tan(math.radians(half_angle))
        a = asb.AeroBuildup(asb.Airplane(wings=[fin(t), fin(-t)], s_ref=1, c_ref=0.5, b_ref=1), op).run()
        one = asb.Wing(symmetric=True, xsecs=fin(t).xsecs)
        b = asb.AeroBuildup(asb.Airplane(wings=[one], s_ref=1, c_ref=0.5, b_ref=1), op).run()
        for k in ("L", "Y", "D", "l_b", "m_b", "n_b"):
            assert float(a[k]) == pytest.approx(float(b[k]), rel=1e-9, abs=1e-9 * abs(float(b["Y"]))), (half_angle, k)


@pytest.mark.parametrize("half_angle", [5.0, 0.03])
def test_halves_partly_paired_are_a_blend_of_both_ends(half_angle):
    """
    Two fins whose roots come apart through the junctions' band (1-2 % of the chord between them) are partly the halves
    of one wing: the analyses of both states blended (`WingStrips._pair_halves`), so the side force and drag stay
    between those at the ends of the band. (With the weight in the equations, a V at 5 degrees had 4.5 times the ends'
    difference more side force, and couple24's fins at 0.03 degrees of splay 4.8 times, contact26's N3.)
    """
    import math

    import numpy as onp

    af = asb.Airfoil("naca0010")
    op = asb.OperatingPoint(velocity=40, alpha_deg=4, beta_deg=3)
    t = math.tan(math.radians(half_angle))
    fin = lambda y, dy: asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=0.5, airfoil=af), asb.WingXSec(xyz_le=[0, y + dy, 1], chord=0.5, airfoil=af)])

    def run(gap):
        r = asb.AeroBuildup(asb.Airplane(wings=[fin(gap / 2, t), fin(-gap / 2, -t)], s_ref=1, c_ref=0.5, b_ref=1), op).run()
        return onp.array([float(r["Y"]), float(r["D"])])

    ends = onp.array([run(0.0), run(0.02)])
    low, high, size = ends.min(axis=0), ends.max(axis=0), onp.abs(ends[1] - ends[0])
    for gap in (0.007, 0.0075, 0.008, 0.0085, 0.009):
        value = run(gap)
        assert onp.all((value >= low - 0.5 * size) & (value <= high + 0.5 * size)), (gap, value, ends)


def test_winglet_leaving_a_tip_through_the_junctions_band_is_smooth():
    """
    A winglet drawn as its own Wing, moved along x off the main wing's tip, leaves it through the junction's band: the
    group's totals (`trefftz_wake._Wake`'s modes and totals) are the blend of those of the wings apart and joined
    (`_states`), not one solve with the weight in it. (There, every weight below 1 gave each wing its own totals, and the
    regularization smoothed the jump at 1 into a bell 2e-4 m wide, where CD rose by 3e-4 and Cn fell by 12%: sheet27's
    N8.)
    """
    import numpy as onp

    af = asb.Airfoil("naca0010")
    xsec = lambda xyz, chord: asb.WingXSec(xyz_le=xyz, chord=chord, airfoil=af)

    def run(dx):
        wings = [
            asb.Wing(symmetric=True, xsecs=[xsec([0, 0, 0], 1.0), xsec([0, 4, 0], 1.0)]),
            asb.Wing(symmetric=True, xsecs=[xsec([dx, 4, 0], 1.0), xsec([0.5 + dx, 4.2, 1.0], 0.5)]),
        ]
        r = asb.AeroBuildup(
            asb.Airplane(wings=wings, xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8),
            asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=3),
        ).run()
        return onp.array([float(r["CD"]), float(r["Cn"])])

    values = onp.array([run(dx) for dx in (1.0748, 1.075, 1.0752, 1.0754, 1.0756)])
    steps = onp.abs(onp.diff(values, axis=0)).max(axis=0)
    assert steps[0] < 3e-5 and steps[1] < 2e-5, steps


def test_winglet_moved_off_the_tip_lies_between_chained_and_apart():
    """
    A winglet drawn as its own Wing, its root moved up off the main wing's tip through the chain's band (1-2% of the
    chord): the chain is a blend of its two states (`WingStrips._pair_halves`, the link at 0 and at 1, the wake's
    junction with it), so every output goes from the chained wing at 1% c to the winglet apart at 2% c, between both.
    (With the link's weight in the 3D factor, CD dipped 3.8e-4 below both ends of the band, 1.5 times their
    difference, and Cn rose above both: offtip30.)
    """
    import numpy as onp

    af = asb.Airfoil("naca0010")
    xsec = lambda xyz, chord: asb.WingXSec(xyz_le=xyz, chord=chord, airfoil=af)

    def run(dz):
        wings = [
            asb.Wing(symmetric=True, xsecs=[xsec([0, 0, 0], 1.0), xsec([0, 4, 0], 1.0)]),
            asb.Wing(symmetric=True, xsecs=[xsec([0, 4, dz], 1.0), xsec([0.5, 4.2, 1.0 + dz], 0.5)]),
        ]
        r = asb.AeroBuildup(
            asb.Airplane(wings=wings, xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8),
            asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=3),
        ).run()
        return onp.array([float(r["CD"]), float(r["CL"]), float(r["Cn"])])

    chained, apart = run(0.01), run(0.02)
    # (Within 5% of their difference: each state also changes a little over the band, CD of the chained wing by 1%)
    margin = 0.05 * onp.abs(apart - chained)
    low, high = onp.minimum(chained, apart) - margin, onp.maximum(chained, apart) + margin
    for dz in (0.012, 0.014, 0.016):
        values = run(dz)
        assert onp.all(values >= low) and onp.all(values <= high), (dz, values, chained, apart)


def test_fin_lifting_off_a_tail_lies_between_on_and_off():
    """
    A fin at the middle of a tail, its root lifted off the tail through the T's band (1-2% of its chord): the T is a
    blend of its two states (`trefftz_wake._junctions`, on and off), so every output goes from the fin on the tail at 1%
    c to the fin apart at 2% c, between both. (With the T's weight in the wake's equations, CD dipped 2.5e-5 below both
    at 1.6% c, 1.2 times their difference, and CY and Cn left them by 0.6 and 0.5 times theirs: bump32.)
    """
    import numpy as onp

    af = asb.Airfoil("naca0010")
    xsec = lambda xyz, chord: asb.WingXSec(xyz_le=xyz, chord=chord, airfoil=af)

    def run(z):
        wings = [
            asb.Wing(symmetric=True, xsecs=[xsec([0, 0, 0], 1.0), xsec([0.1, 4, 0.2], 0.6)]),
            asb.Wing(symmetric=True, xsecs=[xsec([4, 0, 0.3], 0.5), xsec([4.2, 1.2, 0.3], 0.3)]),
            asb.Wing(xsecs=[xsec([4, 0, 0.3 + z], 0.5), xsec([4.3, 0, 1.2 + z], 0.3)]),
        ]
        r = asb.AeroBuildup(
            asb.Airplane(wings=wings, xyz_ref=[0.3, 0, 0], s_ref=6.4, c_ref=0.8, b_ref=8),
            asb.OperatingPoint(velocity=20, alpha_deg=3, beta_deg=4),
        ).run()
        return onp.array([float(r[k]) for k in ("CD", "CL", "CY", "Cn")])

    on, off = run(0.005), run(0.01)
    # (Within 5% of their difference: each state also changes a little over the band)
    margin = 0.05 * onp.abs(off - on)
    low, high = onp.minimum(on, off) - margin, onp.maximum(on, off) + margin
    for z in (0.007, 0.0075, 0.008, 0.0085, 0.009):
        values = run(z)
        assert onp.all(values >= low) and onp.all(values <= high), (z, values, on, off)


def test_wing_end_through_the_plane_of_symmetry_does_not_jump():
    """
    A wing given from tip to tip, one end moved through y = 0: where its weight of two halves (`_two_halves`) is 0, it is
    the wing on one side; in the band (1-2% of the chord across the plane), the blend of the analyses of both
    (`aero_buildup._two_halves_states`). So it is the same at y = -1e-12 m as at 0. (Before, its strips and wake were
    those of two halves as soon as the end crossed the plane, with the weight 0 in their formulas: CD jumped by 0.45%,
    struct27's N4.)
    """
    af = asb.Airfoil("naca0010")

    def run(y):
        wing = asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=1.0, airfoil=af), asb.WingXSec(xyz_le=[0, 4, 0.1], chord=0.8, airfoil=af)])
        return asb.AeroBuildup(
            asb.Airplane(wings=[wing], xyz_ref=[0.25, 0, 0], s_ref=4, c_ref=1, b_ref=8),
            asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=3),
        ).run()

    on, across = run(0.0), run(-1e-12)
    for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        assert float(across[key]) == pytest.approx(float(on[key]), rel=1e-9, abs=1e-12), key
