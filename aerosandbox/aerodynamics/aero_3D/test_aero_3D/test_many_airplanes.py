"""
Many different airplanes at once, with `torch.vmap()` and `jax.vmap()`: each analysis gives the same as a loop.

What cannot run in a batch must raise an error, never give a wrong number. Solvers run for each case, as in a loop.
"""

import warnings

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

# Span, chord, sweep, tail length, alpha, change of the camber: one row for each airplane
P = onp.array([[3.0, 0.3, 0.1, 1.2, 2.0, 0.0], [2.4, 0.25, 0.3, 1.0, 4.0, 0.03]])
FOIL = asb.KulfanAirfoil("naca2412")


def make_airplane(p):
    span, chord, sweep, tail, _, camber = np.asarray(p)
    foil = asb.KulfanAirfoil(
        upper_weights=FOIL.upper_weights + camber,
        lower_weights=FOIL.lower_weights + camber,
        leading_edge_weight=FOIL.leading_edge_weight,
        TE_thickness=FOIL.TE_thickness,
    )
    wing = asb.Wing(
        name="Wing",
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                [sweep * k, k * span / 2, 0.05 * k], chord * (1 - k / 2), airfoil=foil
            )
            for k in (0, 1)
        ],
    )
    # A fin has one side only, and the cases of the batch agree on it. Its tip is wider than its root.
    fin = asb.Wing(
        name="Fin",
        xsecs=[
            asb.WingXSec([tail, 0, z], c * chord, airfoil=FOIL)
            for z, c in ((0, 0.4), (0.3, 0.6))
        ],
    )
    return asb.Airplane(wings=[wing, fin], xyz_ref=[0.3 * chord, 0, 0])


def get_op_point(p):
    return asb.OperatingPoint(velocity=15.0, alpha_deg=np.asarray(p)[4], beta_deg=2.0)


def get_coefficients(results):
    return np.stack(
        [np.reshape(results[k], ()) for k in ("CL", "CY", "CD", "Cl", "Cm", "Cn")]
    )


CASES = {
    "mesh": lambda p: np.ravel(make_airplane(p).mesh_body(method="tri")[0]),
    "geometry": lambda p: np.stack(
        [
            (wing := make_airplane(p).wings[0]).area(),
            wing.span(),
            wing.mean_aerodynamic_chord(),
            wing.aerodynamic_center()[0],
            wing.volume(),
        ]
    ),
    "airfoil": lambda p: np.stack(
        [
            (foil := make_airplane(p).wings[0].xsecs[0].airfoil).max_thickness(),
            foil.max_camber(),
            foil.to_airfoil().LE_radius(),
        ]
    ),
    "AeroBuildup": lambda p: get_coefficients(
        asb.AeroBuildup(make_airplane(p), get_op_point(p)).run()
    ),
    "VortexLatticeMethod": lambda p: get_coefficients(
        asb.VortexLatticeMethod(
            make_airplane(p),
            get_op_point(p),
            spanwise_resolution=2,
            chordwise_resolution=2,
        ).run()
    ),
}


def run_in_a_loop(f, inputs=P):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return onp.stack([onp.asarray(f(p), float) for p in inputs])


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("name", CASES)
def test_torch_vmap_against_a_loop(name, precision):
    torch = pytest.importorskip("torch")
    f = CASES[name]
    batch = torch.vmap(f)(torch.tensor(P, dtype=getattr(torch, precision)))
    assert batch.dtype == getattr(torch, precision)
    tolerance = 1e-5 if precision == "float32" else 1e-11
    expected = run_in_a_loop(f)
    assert batch.numpy() == pytest.approx(expected, rel=tolerance, abs=tolerance)


def make_wings(layout, h):
    """Wings that join or lie in a special place at h = 0, and not at other h."""

    def section(x, y, z, chord):
        return asb.WingXSec([x, y, z], chord, airfoil=FOIL)

    main = asb.Wing(name="Main", symmetric=True, xsecs=[section(0, 0, 0, 0.3), section(0.05, 1.2, 0, 0.3)])
    tail = asb.Wing(name="Tail", symmetric=True, xsecs=[section(2, 0, 0.5 + h, 0.2), section(2, 0.5, 0.5 + h, 0.2)])
    fin = asb.Wing(name="Fin", xsecs=[section(2, 0, 0, 0.25), section(2, 0, 0.5, 0.25)])
    side = asb.Wing(name="Side", symmetric=True, xsecs=[section(0.05, 1.2, 0, 0.3), section(0.05, 1.2, 0.5, 0.3)])
    upper = asb.Wing(name="Upper", symmetric=True, xsecs=[section(0, 0, 0.5 + h, 0.3), section(0.05, 1.2, 0.5 + h, 0.3)])
    down = asb.Wing(name="Down", symmetric=True, xsecs=[section(0.05, 1.2 + h, 0, 0.3), section(0.05, 1.5 + h, -0.3, 0.3)])
    halves = [asb.Wing(name=str(s), xsecs=[section(0, s * h, 0, 0.3), section(0.05, s * (1.2 + h), 0, 0.2)][::s]) for s in (1, -1)]
    return {
        "T-tail": [main, fin, tail],
        "box of three wings": [main, upper, side],
        "two winglets": [main, side, down],
        "wing of two halves": halves,
    }[layout]


@pytest.mark.parametrize("layout", ["T-tail", "box of three wings", "two winglets", "wing of two halves"])
def test_batches_of_which_some_airplanes_join_their_wings(layout):
    """
    The gradients of a T-tail were wrong without an error, those of two halves NaN, a box's drag negative, and that of a wing
    with two winglets on one tip 24% too high.
    """
    torch = pytest.importorskip("torch")

    def get_loads(h):
        return get_coefficients(asb.AeroBuildup(asb.Airplane(wings=make_wings(layout, h)), get_op_point(P[0])).run())

    h = torch.tensor([0.0, 0.3, 0.0, 0.6], dtype=torch.float64)
    for batch in (h, h[::2]):
        loop = [(get_loads(x), torch.func.jacrev(get_loads)(x)) for x in batch[:2]]
        loads, slopes = torch.vmap(get_loads)(batch), torch.vmap(torch.func.jacrev(get_loads))(batch)
        for i, (expected, slope) in enumerate(loop):
            assert loads[i].numpy() == pytest.approx(expected.numpy(), rel=1e-9, abs=1e-11)
            assert slopes[i].numpy() == pytest.approx(slope.numpy(), rel=1e-7, abs=1e-9)
    if layout == "wing of two halves":  # One lifting line, or two

        def get_lift(h):
            return asb.LiftingLine(asb.Airplane(wings=make_wings(layout, h)), get_op_point(P[0])).run()["CL"]

        with pytest.raises(NotImplementedError, match="two halves of one wing in some airplanes"):
            torch.vmap(get_lift)(h)
        assert torch.vmap(get_lift)(1e-12 * h).numpy() == pytest.approx(get_lift(h[0]).item(), rel=1e-9)  # By rounding


@pytest.mark.parametrize("layout", ["box of three wings", "two winglets"])
def test_tail_with_winglets_behind_wings_in_no_chain(layout):
    """The drag was negative, or 18% too high, as soon as the winglets touched the tail, though neither is near the wings."""

    def get_drag(gap):
        def section(x, y, z, chord):
            return asb.WingXSec([x, y, z], chord, airfoil=FOIL)

        tail = asb.Wing(name="Tail", symmetric=True, xsecs=[section(3, 0, 0, 0.2), section(3, 0.5, 0, 0.2)])
        winglet = [section(3, 0.5 + gap, 0, 0.2), section(3.05, 0.5 + gap, 0.2, 0.1)]
        wings = [*make_wings(layout, 0.0), tail, asb.Wing(name="Winglet", symmetric=True, xsecs=winglet)]
        return asb.AeroBuildup(asb.Airplane(wings=wings), get_op_point(P[0])).run()["CD"]

    assert get_drag(gap=0.0) == pytest.approx(get_drag(gap=0.02), rel=0.02)


@pytest.mark.parametrize("has_tail", [False, True])
def test_torch_gradients_of_many_airplanes(has_tail):
    """
    The wing and a tail that is symmetric, too, could be two parts of one wing. They are not, in any case of the batch. With
    the terms for it, which have no weight, the gradients were NaN.
    """
    torch = pytest.importorskip("torch")

    def get_drag(p):
        airplane = make_airplane(p)
        if has_tail:
            xsecs = [asb.WingXSec([p[3], y, 0], 0.15, airfoil=FOIL) for y in (0, 0.3)]
            airplane.wings = [airplane.wings[0], asb.Wing(name="Tail", symmetric=True, xsecs=xsecs)]
        return asb.AeroBuildup(airplane, get_op_point(p)).run()["CD"]

    gradients = torch.vmap(torch.func.grad(get_drag))(torch.tensor(P))
    step = 1e-6
    for p, gradient in zip(P, gradients):
        for i in (0, 3, 5):
            change = step * onp.eye(len(p))[i]
            slope = (get_drag(p + change) - get_drag(p - change)) / (2 * step)
            assert float(gradient[i]) == pytest.approx(slope, rel=1e-5, abs=1e-8)


def get_trimmed_alpha(p):
    airplane, mass = make_airplane(p), asb.MassProperties(mass=1.0, x_cg=0.05)
    return asb.Trim(airplane, asb.OperatingPoint(velocity=15.0), mass, controls=[]).op_point.alpha_deg


@pytest.mark.parametrize(
    "f",
    [
        get_trimmed_alpha,
        lambda p: asb.NonlinearLiftingLine(
            make_airplane(p), get_op_point(p), verbose=False
        ).run()["CL"],
        lambda p: asb.BladeElementMomentum(
            asb.Propeller.from_diameter_and_pitch(0.25, 0.12),
            get_op_point(p),
            rpm=6000,
            model_size="xsmall",
        ).run()["thrust"],
    ],
    ids=["Trim", "NonlinearLiftingLine", "BladeElementMomentum"],
)
def test_torch_vmap_through_solvers(f):
    """Each case solves with its own numbers, as in a loop, and the equations give the batch its exact gradients."""
    torch = pytest.importorskip("torch")
    batch = torch.vmap(torch.func.grad_and_value(f))(torch.tensor(P))
    loop = [torch.func.grad_and_value(f)(p) for p in torch.tensor(P)]
    for got, expected in zip(batch, map(torch.stack, zip(*loop))):
        assert torch.allclose(got, expected, rtol=1e-10, atol=1e-14)
    if f is not get_trimmed_alpha:
        return
    # A case without a solution raises the solver's error, which says which case it is
    tiny = P.copy()
    tiny[1, 0] = 0.01  # Span
    with pytest.raises(asb.Trim.TrimError, match="no trim") as error:
        torch.vmap(f)(torch.tensor(tiny))
    assert error.value.__notes__ == ["In case 1 of the 2 that `torch.vmap()` ran together: its whole batch, or one chunk with `chunk_size=`."]


def test_lifting_line_solves_the_cases_that_its_steps_leave():
    """
    In `torch.vmap()`, `LiftingLine` takes a fixed number of steps for the whole batch. Past the stall (here at 18 deg), they
    don't converge, and that case solves alone, with its numbers: values and gradients of a loop.
    """
    torch = pytest.importorskip("torch")
    p = P[[0, 0]].copy()
    p[1, 4] = 18.0  # Alpha

    def get_CL(p):
        return asb.LiftingLine(make_airplane(p), get_op_point(p)).run()["CL"]

    batch = torch.vmap(torch.func.grad_and_value(get_CL))(torch.tensor(p))
    loop = [torch.func.grad_and_value(get_CL)(q) for q in torch.tensor(p)]
    for got, expected in zip(batch, map(torch.stack, zip(*loop))):
        assert torch.allclose(got, expected, rtol=1e-9, atol=1e-12)


def make_wing_with_a_step(y):
    return asb.Wing(
        symmetric=True, xsecs=[asb.WingXSec([0, y, 0], 1.0) for y in (0, y, 0.5, 2)]
    )


def make_oblique_wing(y):
    return asb.Wing(
        name="Oblique", xsecs=[asb.WingXSec([0, y + dy, 0], 0.4) for dy in (0, 0.6)]
    )


def get_lift_of_oblique_wing(y):
    airplane = asb.Airplane(wings=[make_oblique_wing(y)])
    return asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=10.0)).run()["CL"]


@pytest.mark.parametrize(
    "f, differ, agree, match",
    [
        (
            lambda y: make_wing_with_a_step(y).area(),
            [0.5, 0.3],
            [0.5, 0.5],
            "has a span",
        ),
        (get_lift_of_oblique_wing, [-0.3, 0.1], [0.1, 0.2], "crosses y = 0"),
    ],
    ids=["section without span", "wing across y = 0"],
)
def test_batches_that_differ_in_the_layout_raise_an_error(f, differ, agree, match):
    torch = pytest.importorskip("torch")
    with pytest.raises(NotImplementedError, match=match):
        torch.vmap(f)(torch.tensor(differ, dtype=torch.float64))
    agree = onp.array(agree)
    batch = torch.vmap(f)(torch.tensor(agree)).numpy()
    assert batch == pytest.approx(run_in_a_loop(f, agree), rel=1e-10)


def test_airfoils_with_their_leading_edges_at_different_points():
    torch = pytest.importorskip("torch")

    def get_upper_surface(t):
        x = np.stack([1.0, t, 1 - t, 1.0])
        return asb.Airfoil(
            coordinates=np.stack([x, np.array([0, 0.05, -0.05, 0])], axis=1)
        ).upper_coordinates()

    with pytest.raises(NotImplementedError, match="leading edges"):
        torch.vmap(get_upper_surface)(torch.tensor([0.1, 0.9]))


def test_values_that_all_cases_share_are_known():
    torch, jax = pytest.importorskip("torch"), pytest.importorskip("jax")

    def get_known(x):
        same, different = np.known_value(x * 0 + 2), np.known_value(x)
        assert same == 2 and different is None
        assert (
            np.known_value([x * 0, 1.0]) is None
        )  # Lists stay unknown while a library traces
        return x

    torch.vmap(get_known)(torch.tensor([1.0, 3.0]))
    jax.vmap(get_known)(jax.numpy.array([1.0, 3.0]))


def test_wing_drawn_as_two_panels_in_a_batch():
    """Two panels that meet at y = 0 are one wing also in a batch, where only the shared values are known."""
    torch, jax = pytest.importorskip("torch"), pytest.importorskip("jax")

    def get_CL(chord, symmetric):
        wings = [
            asb.Wing(
                symmetric=symmetric,
                xsecs=[
                    asb.WingXSec([0, 0, 0], chord, twist_deg=2, airfoil=FOIL),
                    asb.WingXSec([0.1, side, 0.1], 0.15, airfoil=FOIL),
                ],
            )
            for side in ([1] if symmetric else [1, -1])
        ]
        return asb.LiftingLine(
            asb.Airplane(wings=wings, s_ref=0.45, c_ref=0.225, b_ref=2),
            asb.OperatingPoint(velocity=20, alpha_deg=3, beta_deg=2, p=0.1),
        ).run()["CL"]

    chords = [0.3, 0.35]
    of_symmetric = [get_CL(chord, symmetric=True) for chord in chords]
    for of_panels in (
        torch.vmap(lambda c: get_CL(c, False))(torch.tensor(chords)),
        jax.vmap(lambda c: get_CL(c, False))(jax.numpy.array(chords)),
    ):
        assert onp.asarray(of_panels) == pytest.approx(of_symmetric, rel=1e-5)


def test_jax_vmap_against_a_loop():
    jax = pytest.importorskip("jax")
    f = CASES["geometry"]
    batch = jax.jit(jax.vmap(f))(jax.numpy.asarray(P, "float32"))
    assert batch == pytest.approx(run_in_a_loop(f), rel=1e-5, abs=1e-5)


def get_size(airplane):
    """A number from the geometry of an airplane, which depends on most of its numbers."""
    wing, fin = airplane.wings
    return (
        wing.area()
        + wing.mean_aerodynamic_chord() * wing.volume()
        + fin.aerodynamic_center()[2]
    )


def test_derivatives_by_an_airplane():
    """
    An airplane is a tree of numbers: `jax.grad()` and `torch.func.grad()` take one, and give an airplane of the derivatives
    by each number in it, as `Opti` computes them. The exponents of a `KulfanAirfoil` stay plain numbers.
    """
    torch, jax = pytest.importorskip("torch"), pytest.importorskip("jax")
    from torch.utils import _pytree

    airplane = make_airplane(P[0])
    numbers, tree = _pytree.tree_flatten(airplane)
    ends = onp.cumsum([onp.size(x) for x in numbers])

    def get_size_of_vector(v):
        starts = ends - [onp.size(x) for x in numbers]
        parts = [
            np.reshape(v[a:b], onp.shape(x)) for x, a, b in zip(numbers, starts, ends)
        ]
        return get_size(tree.unflatten(parts))

    exact = np.gradient_of(
        get_size_of_vector, onp.concatenate([onp.ravel(x) for x in numbers])
    )
    by_torch = torch.func.grad(get_size)(
        _pytree.tree_map(lambda x: torch.as_tensor(x, dtype=torch.float64), airplane)
    )
    by_jax = jax.grad(get_size)(
        jax.tree.map(lambda x: jax.numpy.asarray(x, float), airplane)
    )
    for gradient, get_leaves, tolerance in [
        (by_torch, _pytree.tree_leaves, 1e-12),
        (
            by_jax,
            jax.tree.leaves,
            1e-5,
        ),  # Single precision, unless JAX is set to double
    ]:
        assert type(gradient) is asb.Airplane
        assert gradient.wings[0].xsecs[0].airfoil.N1 == 0.5
        found = onp.concatenate(
            [onp.ravel(onp.asarray(x)) for x in get_leaves(gradient)]
        )
        assert found == pytest.approx(exact, rel=tolerance, abs=tolerance)

    # The leaves of an object are floats, also where it stores integers, so an airplane made as usual goes in as it is
    airplane.parts[0].xsecs[0].chord = 1
    airplane.parts[0].xsecs[0].xyz_le = onp.array([0, 0, 0])
    assert jax.grad(get_size)(airplane).wings[0].xsecs[0].chord > 0


@pytest.mark.parametrize("Analysis", [asb.AeroBuildup, asb.VortexLatticeMethod])
def test_derivatives_by_an_airplane_with_airfoils_of_coordinates(Analysis):
    """An airplane with an `Airfoil` of coordinates, which the analyses fit with a `KulfanAirfoil`, is a tree, too."""
    torch = pytest.importorskip("torch")
    from torch.utils import _pytree

    def make_airplane(chord):
        foil = asb.Airfoil("naca2412")
        xsecs = [
            asb.WingXSec([0, 0, 0], chord, airfoil=foil),
            asb.WingXSec([0.1, 1, 0], 0.2, airfoil=foil),
        ]
        return asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=xsecs)])

    def get_lift(airplane):
        op_point = asb.OperatingPoint(velocity=10, alpha_deg=3)
        options = {"spanwise_resolution": 2, "chordwise_resolution": 2}
        return Analysis(
            airplane,
            op_point,
            **(options if Analysis is asb.VortexLatticeMethod else {}),
        ).run()["CL"]

    airplane = _pytree.tree_map(
        lambda x: torch.as_tensor(x, dtype=torch.float64), make_airplane(0.3)
    )
    gradient = torch.func.grad(get_lift)(airplane)
    exact = np.gradient_of(lambda chord: get_lift(make_airplane(chord)), 0.3)
    assert float(gradient.wings[0].xsecs[0].chord) == pytest.approx(exact, rel=1e-9)


def test_torch_vmap_over_airplanes():
    """`torch.vmap()` takes a batch of airplanes, as one airplane whose numbers have an axis more, in front."""
    torch = pytest.importorskip("torch")
    from torch.utils import _pytree

    airplanes = [make_airplane(p) for p in P]
    batch = _pytree.tree_map(lambda *x: torch.tensor(onp.stack(x)), *airplanes)
    op_point = asb.OperatingPoint(velocity=15.0, alpha_deg=3.0)

    def get_lift(airplane):
        return asb.AeroBuildup(airplane, op_point).run()["CL"]

    lift = torch.vmap(get_lift)(batch).numpy()
    assert lift == pytest.approx([get_lift(x) for x in airplanes], rel=1e-11)


def test_jax_jit_of_a_function_of_an_airplane_traces_it_once():
    jax = pytest.importorskip("jax")
    traces = []

    @jax.jit
    def f(airplane):
        traces.append(airplane)
        return get_size(airplane)

    airplanes = [make_airplane(p) for p in P]
    assert [f(x) for x in airplanes] == pytest.approx(
        [get_size(x) for x in airplanes], rel=1e-5
    )
    assert len(traces) == 1


@pytest.mark.parametrize(
    "Analysis, library",
    [
        *[
            (Analysis, library)
            for Analysis in (asb.AeroBuildup, asb.VortexLatticeMethod)
            for library in ("numbers", "Opti", "torch")
        ],
        # Their batch is a loop
        (asb.LiftingLine, "numbers"),
        (asb.NonlinearLiftingLine, "numbers"),
    ],
)
def test_operating_points_of_any_shape_against_a_loop(Analysis, library):
    """
    The inputs of an operating point broadcast as in NumPy, to the shape of the batch, which each result has, too, also
    those of each wing and fuselage, whose vectors have the shape (..., 3). Their reference values stay numbers. A batch
    of one keeps its axis, and runs on the analysis itself. Spanwise loads have the batch's axes first, too, for batches of
    any shape.

    Analyses that can't take arrays in the airplane say so.
    """
    airplane = make_airplane(P[0])
    alpha, velocity = onp.array([[1.0], [4.0]]), onp.array([10.0, 20, 30])
    if library == "Opti":
        alpha = asb.Opti().variable(alpha)
    elif library == "torch":
        alpha = pytest.importorskip("torch").tensor(alpha)

    def run(**state):
        return Analysis(airplane, asb.OperatingPoint(beta_deg=1.0, **state)).run()

    def assert_equal(batch, point, index):
        for key in ("CL", "CY", "Cm", "F_g", "M_b"):
            assert np.get_value(batch[key][index]) == pytest.approx(
                np.get_value(point[key]), rel=1e-10, abs=1e-9
            ), key
        for key in ("wing_aero_components", "fuselage_aero_components"):
            for of_batch, of_point in zip(batch.get(key, []), point.get(key, [])):
                assert np.shape(of_batch.s_ref) == ()
                assert np.shape(of_batch.F_g) == np.shape(batch["CL"]) + (3,)
                for name in ("F_g", "M_g", "F_w", "M_b", "L", "D", "Y", "l_b", "m_b", "n_b"):  # fmt: skip
                    assert np.get_value(
                        getattr(of_batch, name)[index]
                    ) == pytest.approx(
                        np.get_value(getattr(of_point, name)), rel=1e-10, abs=1e-9
                    ), (key, name)

    point = run(alpha_deg=alpha[0, 0], velocity=velocity[0])
    one = run(alpha_deg=alpha[:1, 0], velocity=velocity[0])
    assert np.shape(one["CL"]) == (1,) and np.shape(one["F_g"]) == (1, 3)
    assert_equal(one, point, 0)
    if hasattr(Analysis, "get_spanwise_loads") and library == "numbers":
        loads = [
            Analysis(
                airplane,
                asb.OperatingPoint(beta_deg=1.0, alpha_deg=a, velocity=velocity[0]),
            )
            for a in (alpha[0, 0], alpha[:1, 0], alpha)  # The last: of shape (2, 1)
        ]
        loads[1].run()
        expected, of_one, of_two = (analysis.get_spanwise_loads() for analysis in loads)
        assert of_one["y"] == pytest.approx(expected["y"]) == of_two["y"]
        for key in ("CL", "shear", "internal_F_g", "root_bending_moment", "root_M_g"):
            assert np.shape(of_one[key]) == (1,) + np.shape(expected[key])
            assert np.shape(of_two[key]) == (2, 1) + np.shape(expected[key])
            assert of_one[key][0] == pytest.approx(expected[key]), key
            assert of_two[key][0, 0] == pytest.approx(expected[key], rel=1e-10), key
        second = Analysis(
            airplane,
            asb.OperatingPoint(beta_deg=1.0, alpha_deg=alpha[1, 0], velocity=velocity[0]),
        )
        assert of_two["root_M_g"][1, 0] == pytest.approx(
            second.get_spanwise_loads()["root_M_g"], rel=1e-10
        )

    batch = run(alpha_deg=alpha, velocity=velocity)
    assert np.shape(batch["CL"]) == (2, 3)
    for i, j in onp.ndindex(2, 3):
        assert_equal(batch, run(alpha_deg=alpha[i, 0], velocity=velocity[j]), (i, j))
    assert (
        Analysis in (asb.VortexLatticeMethod, asb.NonlinearLiftingLine)
        or len(batch["wing_aero_components"]) > 1
    )

    # Deflections broadcast with the batch, too: here one for each speed. One that doesn't broadcast is an error.
    deflections = onp.array([0.0, 4.0, -6.0])
    airplane.parts[0].xsecs[0].control_surfaces = [asb.ControlSurface(deflection_deg=deflections)]
    batch = run(alpha_deg=alpha, velocity=velocity)
    for i, j in onp.ndindex(2, 3):
        airplane.parts[0].xsecs[0].control_surfaces = [asb.ControlSurface(deflection_deg=deflections[j])]
        assert_equal(batch, run(alpha_deg=alpha[i, 0], velocity=velocity[j]), (i, j))
    airplane.parts[0].xsecs[0].control_surfaces = [asb.ControlSurface(deflection_deg=onp.zeros(6))]
    with pytest.raises(ValueError, match=r"the deflection of 'Untitled' \(6,\) don't broadcast"):
        run(alpha_deg=alpha, velocity=velocity)
    if Analysis is not asb.AeroBuildup:  # A hinge point is geometry: a batch of airplanes
        surface = asb.ControlSurface(hinge_point=onp.array([0.7, 0.8]))
        airplane.parts[0].xsecs[0].control_surfaces = [surface]
        with pytest.raises(ValueError, match="batch of airplanes"):
            run(alpha_deg=1.0, velocity=10.0)


@pytest.mark.parametrize(
    "Analysis", [asb.AeroBuildup, asb.VortexLatticeMethod, asb.LiftingLine]
)
def test_stability_derivatives_of_a_batch_against_a_loop(Analysis):
    """The exact derivatives of a batch of operating points are those of each point, and so are the secants."""
    airplane = make_airplane(P[0])
    alpha, velocity = onp.array([[1.0], [4.0]]), onp.array([10.0, 20, 30])

    def run(steps, **state):
        op_point = asb.OperatingPoint(beta_deg=1.0, q=0.2, **state)
        return Analysis(airplane, op_point).run_with_stability_derivatives(**steps)

    for steps in ({}, dict(alpha_step_deg=2, beta_step_deg=3)):
        batch = run(steps, alpha_deg=alpha, velocity=velocity)
        for i, j in onp.ndindex(2, 3):
            point = run(steps, alpha_deg=alpha[i, 0], velocity=velocity[j])
            for key in ("CL", "CLa", "Cma", "Cnb", "Clp", "CDq", "Cnr", "x_np"):
                assert batch[key][i, j] == pytest.approx(point[key], rel=1e-9, abs=1e-12), key
