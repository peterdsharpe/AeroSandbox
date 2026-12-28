"""
The tree of an analysis object for JAX and PyTorch holds its inputs, not the results that `run()` stores on it, so that
`torch.func.grad()`, which flattens its argument again after the call, works over an analysis object.
"""

import pytest

import aerosandbox as asb

ANALYSES = [
    (asb.VortexLatticeMethod, {"spanwise_resolution": 2, "chordwise_resolution": 2}),
    (asb.LiftingLine, {}),
    (asb.NonlinearLiftingLine, {}),
    (asb.AeroBuildup, {}),
]
IDS = [cls.__name__ for cls, _ in ANALYSES]


def make_airplane(deflect: bool) -> asb.Airplane:
    surfaces = [asb.ControlSurface(name="Flap", deflection_deg=5.0)] if deflect else []
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[0, 0, 0],
                chord=1.0,
                airfoil=asb.Airfoil("naca0012"),
                control_surfaces=surfaces,
            ),
            asb.WingXSec(xyz_le=[0, 5, 0], chord=0.5, airfoil=asb.Airfoil("naca0012")),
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


@pytest.mark.parametrize("deflect", [False, True], ids=["", "deflected"])
@pytest.mark.parametrize("cls, kwargs", ANALYSES, ids=IDS)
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
