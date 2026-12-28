"""
The tree of an analysis object for JAX and PyTorch holds its inputs, not the results that `run()` stores on it, so that
`torch.func.grad()`, which flattens its argument again after the call, works over an analysis object.
"""

import pytest

import aerosandbox as asb

ANALYSES = [
    (asb.VortexLatticeMethod, {"spanwise_resolution": 1, "chordwise_resolution": 2}),
    (asb.LiftingLine, {"spanwise_resolution": 1}),
    (asb.NonlinearLiftingLine, {"spanwise_resolution": 1}),
    (asb.AeroBuildup, {}),
]
IDS = [cls.__name__ for cls, _ in ANALYSES]


def make_airplane(deflect: bool) -> asb.Airplane:
    """A small airplane: a Kulfan airfoil has few numbers, so `jacfwd()` has few directions."""
    surfaces = [asb.ControlSurface(name="Flap", deflection_deg=5.0)] if deflect else []
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[0, 0, 0],
                chord=1.0,
                airfoil=asb.KulfanAirfoil("naca0012"),
                control_surfaces=surfaces,
            ),
            asb.WingXSec(
                xyz_le=[0, 5, 0], chord=0.5, airfoil=asb.KulfanAirfoil("naca0012")
            ),
        ],
    )
    return asb.Airplane(xyz_ref=[0.02, 0, 0], wings=[wing])


def make_op_point() -> asb.OperatingPoint:
    return asb.OperatingPoint(velocity=20, alpha_deg=5)


def reference_gradients(cls, kwargs, deflect: bool) -> list[list]:
    """
    The gradients of Cm by the numbers of the airplane and of the operating point, by plain autograd: tensors that
    require gradients build the analysis, which runs. (`xyz_ref` follows that of the airplane.)
    """
    torch = pytest.importorskip("torch")
    from torch.utils import _pytree as tree

    tensors, inputs = [], []
    for make in (lambda: make_airplane(deflect), make_op_point):
        made = []  # The tensors themselves: objects store views of them, which get no `grad`
        inputs.append(
            tree.tree_map(
                lambda x: made.append(
                    torch.tensor(x, dtype=torch.float64, requires_grad=True)
                )
                or made[-1],
                make(),
            )
        )
        tensors.append(made)
    analysis = cls(*inputs, **kwargs)
    leaves = tree.tree_leaves(analysis)
    torch.as_tensor(analysis.run()["Cm"]).backward()
    after = tree.tree_leaves(analysis)  # None of the results
    assert len(after) == len(leaves) and all(a is b for a, b in zip(after, leaves))
    return [[0 * x.detach() if x.grad is None else x.grad for x in t] for t in tensors]


def assert_close(gradient, expected: list) -> None:
    """The gradients of an airplane or an operating point equal those of plain autograd."""
    import torch
    from torch.utils import _pytree as tree

    leaves = tree.tree_leaves(gradient)
    assert len(leaves) == len(expected)
    for x, value in zip(leaves, expected):
        assert torch.as_tensor(x).numpy() == pytest.approx(
            value.numpy(), rel=1e-9, abs=1e-13
        )


@pytest.mark.parametrize(
    "cls, kwargs, deflect",
    [
        pytest.param(
            cls,
            kwargs,
            deflect,
            id=f"{cls.__name__}-{'deflected' if deflect else ''}",
            marks=[
                pytest.mark.xfail(
                    strict=True,
                    reason="The VLM's derivative of Cm by the hinge point of a flap on a KulfanAirfoil is NaN, "
                    "also by plain autograd",
                )
            ]
            if cls is asb.VortexLatticeMethod and deflect
            else [],
        )
        for deflect in (False, True)
        for cls, kwargs in ANALYSES
    ],
)
def test_torch_func_over_analysis_objects(cls, kwargs, deflect):
    torch = pytest.importorskip("torch")
    from torch.utils import _pytree as tree

    airplane, op_point = reference_gradients(cls, kwargs, deflect)

    def Cm(analysis):
        return torch.as_tensor(analysis.run()["Cm"])

    for transform in (torch.func.grad, torch.func.jacrev, torch.func.jacfwd):
        analysis = tree.tree_map(
            lambda x: torch.tensor(x, dtype=torch.float64),
            cls(make_airplane(deflect), make_op_point(), **kwargs),
        )
        n_leaves = len(tree.tree_leaves(analysis))
        gradient = transform(Cm)(analysis)
        assert len(tree.tree_leaves(gradient)) == n_leaves  # The tree of the inputs
        assert_close(gradient.airplane, airplane)
        assert_close(gradient.op_point, op_point)


def make_placed_airplane() -> asb.Airplane:
    """Wings that placement and `deform()` give model data after their construction: turned by frames, lofted, bent."""
    airfoil = asb.Airfoil("naca2412")

    def wing(name, xsecs, **kwargs):
        return asb.Wing(
            name=name,
            xsecs=[
                asb.WingXSec(xyz_le=xyz, chord=chord, airfoil=airfoil, twist_deg=twist)
                for xyz, chord, twist in xsecs
            ],
            **kwargs,
        )

    main = wing(
        "Main",
        [([0, 0, 0], 1.0, 2.0), ([0.2, 2, 0.1], 0.6, 0.0), ([0.5, 4, 0.4], 0.3, -2.0)],
        symmetric=True,
        loft="smooth",
        frame=asb.Frame(axis=[0, 1, 0], angle_deg=8.0),
    )
    tail = wing(
        "Tail",
        [([3, 0, 0], 0.5, 0.0), ([3.1, 1, 0], 0.3, 0.0)],
        symmetric=True,
        frame=asb.Frame(axis=[0, 0, 1], angle_deg=15.0),
    )
    fin = wing("Fin", [([3, 0, 0], 0.6, 2.0), ([3.3, 0, 1.0], 0.3, 0.0)])
    fin = fin.deform(displacements=[[0, 0], [0.3, 0], [0, 0]], twist_deg=[0, 3])
    return asb.Airplane(wings=[main, tail, fin])


PLACED = [
    (asb.VortexLatticeMethod, {"spanwise_resolution": 2, "chordwise_resolution": 2}),
    (asb.AeroBuildup, {}),
    (asb.LiftingLine, {"spanwise_resolution": 1}),
]
COEFFICIENTS = ("CL", "CY", "Cl", "Cm", "Cn")


def make_placed_analysis(cls, kwargs):
    return cls(
        make_placed_airplane(),
        asb.OperatingPoint(velocity=20.0, alpha_deg=4.0, beta_deg=3.0),
        **kwargs,
    )


def assert_same(results, expected) -> None:
    values = [float(results[k]) for k in COEFFICIENTS]
    assert values == pytest.approx(
        [float(expected[k]) for k in COEFFICIENTS], rel=1e-9, abs=1e-12
    )


@pytest.mark.parametrize("cls, kwargs", PLACED, ids=[c.__name__ for c, _ in PLACED])
def test_trees_keep_what_placement_and_deform_set(cls, kwargs):
    """Through a tree of JAX or PyTorch, an analysis of such an airplane gives what it gives without one."""
    from aerosandbox import common

    expected = make_placed_analysis(cls, kwargs).run()
    numbers, fixed = common._to_tree(make_placed_analysis(cls, kwargs))
    assert_same(common._from_tree(fixed, numbers).run(), expected)

    jax = pytest.importorskip("jax")
    leaves, structure = jax.tree.flatten(make_placed_analysis(cls, kwargs))
    assert_same(jax.tree.unflatten(structure, leaves).run(), expected)


@pytest.mark.parametrize(
    "cls, kwargs",
    [
        pytest.param(
            cls,
            kwargs,
            id=cls.__name__,
            marks=[
                pytest.mark.xfail(
                    strict=True,
                    reason="AeroBuildup on float64 tensors differs from NumPy by up to 0.6% for this airplane",
                )
            ]
            if cls is asb.AeroBuildup
            else [],
        )
        for cls, kwargs in PLACED
    ],
)
def test_torch_func_through_placed_and_deformed_wings(cls, kwargs):
    torch = pytest.importorskip("torch")
    from torch.utils import _pytree as tree

    expected = make_placed_analysis(cls, kwargs).run()

    def f(analysis):
        results = analysis.run()
        coefficients = torch.stack([torch.as_tensor(results[k]) for k in COEFFICIENTS])
        return coefficients[0], coefficients

    analysis = tree.tree_map(
        lambda x: torch.tensor(x, dtype=torch.float64), make_placed_analysis(cls, kwargs)
    )
    _, (_, coefficients) = torch.func.grad_and_value(f, has_aux=True)(analysis)
    assert_same(dict(zip(COEFFICIENTS, coefficients.detach())), expected)
