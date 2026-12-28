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


INDICES = torch.tensor([[0, 2], [1, 1], [3, 0]])
X = onp.arange(24.0).reshape(2, 3, 4)


@pytest.mark.parametrize(
    "f",
    [
        lambda x, i: np.take(x, i, axis=-1),
        lambda x, i: np.take(x, i),
        lambda x, i: np.take(x, i[1], axis=1),
        lambda x, i: np.take_along_axis(x, np.broadcast_to(i[:, None, None], (2, 2, 4)), axis=1),
        lambda x, i: x[0, :, i],  # PyTorch alone puts the axis of `i` last
        lambda x, i: x[1, ..., i],
        lambda x, i: x[::-1, 1, i],
        lambda x, i: x[:, 2::-2, i],
        lambda x, i: x[1, 2, i[0]],  # PyTorch alone takes an index of no axes by its value
        lambda x, i: x[i[0], :, i],
    ],
)
def test_indices(f):
    """As NumPy, for indices that `torch.vmap()` passes in (at most 2 on the first axes)."""
    x, indices = torch.tensor(X), INDICES % 2
    got = torch.vmap(lambda i: f(np.adopt(x), i))(indices)
    assert onp.array_equal(got.numpy(), onp.stack([f(X, i) for i in indices.numpy()]))
    gradient = lambda x, i: torch.func.grad(lambda x: f(np.adopt(x), i).sum())(x)
    got = torch.vmap(gradient, (None, 0))(x, indices)
    assert torch.equal(got, torch.stack([gradient(x, i) for i in indices]))


@pytest.mark.parametrize("index", [lambda i: (slice(None, None, -1), 0, i), lambda i: (1, i[0], i)])
def test_setitem(index):
    """Without a position twice: there, the derivative goes to each new value, where NumPy keeps only the last one."""
    indices = torch.tensor([[0, 1], [1, 0], [2, 1]])

    def put(x, i, new):
        x[index(i)] = new
        return x

    new = torch.tensor([-1.0, -2.0], dtype=torch.float64)
    f = lambda i, new: put(np.adopt(torch.tensor(X)) + 0 * i.sum(), i, new).sum() * new.sum()
    got = torch.vmap(torch.func.grad(f, argnums=1))(indices, new.expand(3, 2))
    assert torch.allclose(got, torch.stack([torch.func.grad(f, argnums=1)(i, new) for i in indices]))
    got = torch.vmap(lambda i: put(np.adopt(torch.tensor(X)) + 0 * i.sum(), i, -1.0))(indices)
    assert onp.array_equal(got.numpy(), onp.stack([put(X.copy(), i, -1.0) for i in indices.numpy()]))


def test_needs_values():
    with pytest.raises(ValueError, match="torch.vmap"):
        torch.vmap(lambda n: np.repeat(np.adopt(torch.ones(2)), n))(torch.tensor([1, 2]))
