"""
`torch.vmap()` through functions that take indices, which have no values in it: each gives what a loop of single calls
gives, as do their derivatives.
"""

from collections.abc import Callable

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

torch = pytest.importorskip("torch")

ALTITUDES = torch.tensor([-500.0, 0.0, 1000.0, 11500.0, 30000.0], dtype=torch.float64)
GRID = onp.linspace(0, 3, 5)
TABLE = onp.sin(GRID)[:, None] * onp.cos(GRID)[None, :] + GRID[None, :] ** 2


def _operating_point(altitude):
    return asb.OperatingPoint(atmosphere=asb.Atmosphere(altitude=altitude), velocity=30.0)


CASES: dict[str, Callable] = {
    "temperature": lambda a: asb.Atmosphere(altitude=a).temperature(),
    "density": lambda a: asb.Atmosphere(altitude=a).density(),
    "pressure": lambda a: asb.Atmosphere(altitude=a).pressure(),
    "dynamic_pressure": lambda a: _operating_point(a).dynamic_pressure(),
    "reynolds": lambda a: _operating_point(a).reynolds(reference_length=1.5),
    "interpn": lambda a: np.interpn(
        (GRID, GRID), TABLE, np.stack([a, a / 2])[None] / 10000, method="bspline", bounds_error=False
    ),
    "interp": lambda a: np.interp(a, GRID * 10000, onp.cos(GRID)),
}


def _loop(f, x):
    return torch.stack([torch.as_tensor(f(i)).reshape(()) for i in x])


@pytest.mark.parametrize("name", CASES)
def test_vmap_is_a_loop(name):
    f = lambda a: torch.as_tensor(CASES[name](a)).reshape(())
    x = ALTITUDES.clamp(0, 30000) if name.startswith("interp") else ALTITUDES
    assert torch.allclose(torch.vmap(f)(x), _loop(f, x), rtol=1e-10)
    jacobian = torch.vmap(torch.func.jacrev(f))(x)
    assert torch.allclose(jacobian, _loop(torch.func.jacrev(f), x), rtol=1e-10)
    assert torch.all(jacobian != 0)


INDICES = torch.tensor([[0, 1], [1, 0], [0, 1]])  # No position twice in a row, and at most 1 for the first axis
X = onp.arange(24.0).reshape(2, 3, 4)
_ = slice(None)
INDEXES = {  # Of `X`, with the indices `i` of a row
    "i": lambda i: i,
    "0, :, i": lambda i: (0, _, i),  # PyTorch alone puts the axis of `i` last
    "1, ..., i": lambda i: (1, ..., i),
    "::-1, 1, i": lambda i: (slice(None, None, -1), 1, i),
    ":, 2::-2, i": lambda i: (_, slice(2, None, -2), i),
    "1, 2, i0": lambda i: (1, 2, i[0]),  # PyTorch alone takes an index of no axes by its value
    "i0, :, i": lambda i: (i[0], _, i),
    ":, i": lambda i: (_, i),  # Under vmap, PyTorch alone writes `x[:, i] = new` elsewhere
    ":, i0": lambda i: (_, i[0]),
    "..., i": lambda i: (..., i),
    "::-1, i0": lambda i: (slice(None, None, -1), i[0]),
    ":, :, i": lambda i: (_, _, i),
    "None, :, i": lambda i: (None, _, i),
    "i0, None, i": lambda i: (i[0], None, i),
    "i, ..., i": lambda i: (i, ..., i),
    "True, i": lambda i: (True, i),  # NumPy takes `True` as a mask of no axes, which adds an axis of one
    "i, :, True": lambda i: (i, _, True),
    "[i0, i1]": lambda i: [i[0], i[1]],  # One array, as in NumPy: PyTorch alone takes it as `i0, i1`
    ":, [i0, i1]": lambda i: (_, [i[0], i[1]]),
}
TAKES = [
    lambda x, i: np.take(x, i, axis=-1),
    lambda x, i: np.take(x, i),
    lambda x, i: np.take(x, i[1], axis=1),
    lambda x, i: np.take_along_axis(x, np.broadcast_to(i[:, None, None], (2, 2, 4)), axis=1),
]


@pytest.mark.parametrize(
    "f", TAKES + [lambda x, i, index=index: x[index(i)] for index in INDEXES.values()], ids=range(len(TAKES) + len(INDEXES))
)
def test_indices(f):
    """As NumPy, for indices that `torch.vmap()` passes in, and with a tensor without it."""
    x = torch.tensor(X)
    want = onp.stack([f(X, i) for i in INDICES.numpy()])
    assert onp.array_equal(torch.vmap(lambda i: f(np.adopt(x), i))(INDICES).numpy(), want)
    assert onp.array_equal(torch.stack([f(np.adopt(x), i) for i in INDICES]).numpy(), want)
    gradient = lambda x, i: torch.func.grad(lambda x: f(np.adopt(x), i).sum())(x)
    got = torch.vmap(gradient, (None, 0))(x, INDICES)
    assert torch.equal(got, torch.stack([gradient(x, i) for i in INDICES]))


@pytest.mark.parametrize("index", INDEXES.values(), ids=INDEXES.keys())
def test_setitem(index):
    """
    As NumPy, without a position twice: there, any one of the new values stays under `torch.vmap()`, and each of them
    gets a derivative, where NumPy keeps the last one.
    """
    weights = torch.tensor(X) + 1

    def put(x, i, new):
        x[index(i)] = new
        return x

    def f(i, new):
        return (put(np.adopt(torch.tensor(X)) + 0 * i.sum(), i, new) * weights).sum()

    shape = X[index(INDICES[0].numpy())].shape
    new = 100 + torch.arange(float(onp.prod(shape)), dtype=torch.float64).reshape(shape)
    for got in [torch.vmap(f, (0, None))(INDICES, new), torch.stack([f(i, new) for i in INDICES])]:
        assert onp.array_equal(got.numpy(), [(put(X.copy(), i, new.numpy()) * (X + 1)).sum() for i in INDICES.numpy()])
    gradient = torch.func.grad(f, argnums=1)
    want = onp.stack([(X + 1)[index(i)] for i in INDICES.numpy()])
    assert onp.array_equal(torch.vmap(gradient, (0, None))(INDICES, new).numpy(), want)
    assert onp.array_equal(torch.stack([gradient(i, new) for i in INDICES]).numpy(), want)


def test_indices_under_torch_compile():
    """As NumPy also under `torch.compile()`, which would run PyTorch's indexing alone, whose axes differ here."""
    if not torch._dynamo.is_dynamo_supported():
        pytest.skip("torch.compile() does not work with this Python")
    i = INDICES[0]
    got = torch.compile(lambda x: np.adopt(x)[0, :, i], backend="eager")(torch.tensor(X))
    assert onp.array_equal(got.numpy(), X[0, :, i.numpy()])
    for f in [lambda x: np.adopt(x)[i], lambda x: np.adopt(x)[np.adopt(x) > 10]]:  # Also as one graph
        torch._dynamo.reset()
        assert torch.equal(torch.compile(f, backend="eager", fullgraph=True)(torch.tensor(X)), f(torch.tensor(X)))
    # Without compiling, a plain tensor indexed by an `Array` keeps PyTorch's rules
    assert torch.equal(torch.tensor(X)[0, :, np.adopt(i)], torch.tensor(X)[0, :, i])


def test_writes_and_operators_under_torch_compile():
    """
    `x[...] = new` and the operators as without compiling, also as one graph, where PyTorch's rules differ from NumPy's:
    the axes of `x[0, :, i]`, a value of single precision, a position twice (the last value stays, with its derivative
    only), under `torch.compile(torch.vmap(f))`, `x += y` (a new array), and masks and integers with floats.
    """
    if not torch._dynamo.is_dynamo_supported():
        pytest.skip("torch.compile() does not work with this Python")
    i, repeated = torch.tensor([2, 0, 3]), torch.tensor([1, 1, 0])

    def write(x, new):
        x = np.adopt(x) + 0
        x[0, :, i] = new
        x[1, repeated, ::-2] = new[:, :2] * 2
        return x

    def operators(x):
        x = np.adopt(x)
        y = x
        x += 1.0
        mask = x > 5
        return y, x, mask * 1.5, 1 - x, (mask * 2) // 3, np.max(mask, axis=1)

    x = torch.tensor(X)
    new = (100 + torch.arange(9.0).reshape(3, 3)).requires_grad_()  # Single precision, into double
    want = X.copy()
    want[0, :, i.numpy()] = new.detach().numpy()
    want[1, repeated.numpy(), ::-2] = new.detach().numpy()[:, :2] * 2
    weights = torch.tensor(X) + 1
    gradient = torch.func.grad(lambda new: (write(x, new) * weights).sum())(new.detach())
    compilers = [
        lambda f: torch.compile(f, backend="eager", fullgraph=True),
        lambda f: torch.compile(f, backend="aot_eager", dynamic=True),
    ]
    for compile in compilers:
        torch._dynamo.reset()
        got = compile(write)(x, new)
        assert onp.array_equal(got.detach().numpy(), want)
        new.grad = None
        (got * weights).sum().backward()
        assert new.grad is not None and torch.equal(new.grad, gradient.float())
        torch._dynamo.reset()
        for a, b in zip(compile(operators)(x), operators(x), strict=True):
            assert torch.equal(a, b) and a.dtype == b.dtype
    assert onp.array_equal(operators(x)[0].numpy(), X) and operators(x)[5].dtype == torch.bool
    torch._dynamo.reset()

    def vmapped(i):
        x = np.adopt(torch.tensor(X)) + 0 * i.sum()
        x[..., i] = torch.tensor([7.0, 8.0])
        return x

    got = torch.compile(torch.vmap(vmapped), backend="eager")(INDICES)
    assert torch.equal(got, torch.stack([vmapped(i) for i in INDICES]))


def test_mask():
    with pytest.raises(ValueError, match="mask"):
        torch.vmap(lambda x: np.adopt(x)[x > 0])(torch.tensor([[1.0, -1.0], [2.0, 3.0]]))


def test_needs_values():
    with pytest.raises(ValueError, match="torch.vmap"):
        torch.vmap(lambda n: np.repeat(np.adopt(torch.ones(2)), n))(torch.tensor([1, 2]))
