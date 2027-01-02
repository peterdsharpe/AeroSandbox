"""
`torch.vmap()` through functions that take indices, which have no values in it: each gives what a loop of single calls
gives, as do their derivatives.
"""

import subprocess
import sys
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


INDICES = torch.tensor([[0, 1], [1, 0], [1, 1]])  # At most 1 for the first axis; the last row has a position twice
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
def test_setitem(index, as_captured):
    """
    As NumPy, also where nobody can read the indices, as in `torch.vmap()` and while a CUDA graph is captured: of several
    new values for one position, the last stays, and only that one has a derivative. (PyTorch alone keeps any of them.)
    """
    weights = torch.tensor(X) + 1

    def put(x, i, new):
        x[index(i)] = new
        return x

    def f(i, new):
        return (put(np.adopt(torch.tensor(X)) + 0 * i.sum(), i, new) * weights).sum()

    shape = X[index(INDICES[0].numpy())].shape
    new = 100 + torch.arange(float(onp.prod(shape)), dtype=torch.float64).reshape(shape)

    def in_each_way(f):
        captured = [as_captured(f, i, new) for i in INDICES]
        return torch.vmap(f, (0, None))(INDICES, new), torch.stack([f(i, new) for i in INDICES]), torch.stack(captured)

    def is_last(i):
        positions = onp.arange(X.size).reshape(X.shape)[index(i)]
        later = positions.ravel()[:, None] == positions.ravel()
        return ~onp.triu(later, 1).any(axis=1).reshape(positions.shape)

    for got in in_each_way(f):
        assert onp.array_equal(got.numpy(), [(put(X.copy(), i, new.numpy()) * (X + 1)).sum() for i in INDICES.numpy()])
    want = onp.stack([(X + 1)[index(i)] * is_last(i) for i in INDICES.numpy()])
    for got in in_each_way(torch.func.grad(f, argnums=1)):
        assert onp.array_equal(got.numpy(), want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No GPU")
def test_setitem_in_a_cuda_graph():
    i, graph = torch.tensor([0, 1, 2], device="cuda"), torch.cuda.CUDAGraph()

    def put(i):
        x = np.adopt(torch.zeros(4, device="cuda"))
        x[i] = 1.0 + torch.arange(3.0, device="cuda")
        return x

    put(i)
    with torch.cuda.graph(graph):
        x = put(i)
    for index in ([2, 0, 3], [1, 1, 0], [3, 3, 3]):
        i.copy_(torch.tensor(index))
        graph.replay()
        want = onp.zeros(4)
        want[index] = [1, 2, 3]
        assert onp.array_equal(x.cpu().numpy(), want)


def test_indices_under_torch_compile():
    """As NumPy also under `torch.compile()`, which would run PyTorch's indexing alone, whose axes differ here."""
    if not torch._dynamo.is_dynamo_supported():
        pytest.skip("torch.compile() does not work with this Python")
    i = INDICES[0]
    got = torch.compile(lambda x: np.adopt(x)[0, :, i], backend="eager")(torch.tensor(X))
    assert onp.array_equal(got.numpy(), X[0, :, i.numpy()])
    # Also as one graph, and with slices that run backwards, empty ones too
    _ = slice(None)
    for index in [i, (slice(0, -1, -1),), (slice(-2, -1, -2), _, i), (0, -2, slice(3, -1, -2)), (slice(None, None, -1), [0, 1])]:
        torch._dynamo.reset()
        f = lambda x, index=index: np.adopt(x)[index]
        got = torch.compile(f, backend="eager", fullgraph=True)(torch.tensor(X))
        assert got.shape == X[index].shape and onp.array_equal(got.numpy(), X[index])
    for f in [lambda x: np.adopt(x)[np.adopt(x) > 10]]:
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


def test_methods_and_numpy_under_torch_compile():
    """
    Under `torch.compile()` too, the methods of PyTorch do what PyTorch says, with keywords, in place and with `out=`,
    where the operators follow NumPy's rules, for each function of PyTorch that `torch.compile()` sends for an operator;
    and a function of NumPy itself of an array is that of `aerosandbox.numpy`, as without compiling.
    """
    if not torch._dynamo.is_dynamo_supported():
        pytest.skip("torch.compile() does not work with this Python")
    from aerosandbox.numpy._torch import _UNDER_COMPILE

    names = sorted({getattr(f, "__name__") for f in _UNDER_COMPILE} - {"__getitem__", "__setitem__"})

    def methods(x, y, mask):
        z = x
        results = [getattr(x * 1, name)(y) for name in names if not name.startswith("_")]
        results += [x.add(y, alpha=2), x.sub(y, alpha=3), x.div(y, rounding_mode="floor"), mask.mul(1.5)]
        out = torch.empty(3, dtype=torch.float64)
        torch.add(x, y, out=out)
        x.add_(y)
        x.mul_(2)
        return *results, out, z, 1 - np.max(mask), mask * 1.5, onp.outer(x, y)

    def arrays():
        x, y = torch.tensor([1.0, -2.0, 3.0]), torch.tensor([4.0, 5.0, -7.0])
        return np.adopt(x.double()), np.adopt(y.double()), np.adopt(x > 0)

    want = methods(*arrays())
    for fullgraph in (False, True):
        torch._dynamo.reset()
        for a, b in zip(torch.compile(methods, backend="eager", fullgraph=fullgraph)(*arrays()), want, strict=True):
            assert torch.equal(torch.as_tensor(a), torch.as_tensor(b)) and a.dtype == b.dtype
    assert want[-4][0] == 10 and want[-2].dtype == torch.float64  # In place, and NumPy's precision for a mask
    torch._dynamo.reset()
    x = np.adopt(torch.tensor([0.5, 1.5], dtype=torch.float32))
    assert torch.compile(lambda x: np.linspace(x[0], x[1], 3), backend="eager")(x).dtype == torch.float32

    def statistics(u):  # Along one axis and several, as one graph
        functions = [
            lambda a: np.quantile(u, 0.3, axis=a), lambda a: np.median(u, axis=a), lambda a: np.nanmedian(u, axis=a),
            lambda a: np.percentile(u, [30, 60], axis=a), lambda a: np.nanquantile(u, 0.3, axis=a),
            lambda a: np.prod(u, axis=a),
        ]  # fmt: skip
        return [f(axis) for axis in (-1, (0, 1)) for f in functions]

    u = np.adopt(torch.tensor([[[0.5, -1.0], [2.0, onp.nan]], [[3.0, 1.0], [0.0, 4.0]]], dtype=torch.float64))
    torch._dynamo.reset()
    for a, b in zip(torch.compile(statistics, backend="eager", fullgraph=True)(u), statistics(u), strict=True):
        torch.testing.assert_close(a, b, equal_nan=True)


def test_operators_of_all_operands_under_torch_compile():
    """
    Each operator and in-place operator, with a plain tensor, an array (of double and of single precision), a mask, a
    number and an array of NumPy on either side, gives under `torch.compile()` what it gives without, as one graph: the
    values, their types and precision, and the same changes of its operands, as `t += x` of a plain tensor `t` in place.
    Only `y += x` of an array `y` of NumPy raises an error, where NumPy fills `y` with NaN without compiling.
    """
    if not torch._dynamo.is_dynamo_supported():
        pytest.skip("torch.compile() does not work with this Python")
    import operator

    kinds = {
        "tensor": lambda t: t.clone(),
        "array": lambda t: np.adopt(t.clone()),
        "array32": lambda t: np.adopt(t.float()),
        "mask": lambda t: np.adopt(t.float()) > 0,  # Of single precision
        "number": lambda t: 1.5,
        "int": lambda t: 2,
        "numpy": lambda t: onp.broadcast_to(1.5, (3,)),
        "writable numpy": lambda t: onp.full(3, 1.5),
    }
    names = (
        "add sub mul truediv floordiv mod pow matmul lt le gt ge eq ne and_ or_ iadd isub imul itruediv ipow ifloordiv imod "
        "iand ior"
    )

    def run(t, cases):
        results = []
        for name, left, right in cases:
            a, b = kinds[left](t), kinds[right](t * 2 - 1)
            x, y = a, b
            results.append((getattr(operator, name)(x, y), a, b))
        return results

    t = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)
    cases, want, refused = [], [], []
    for name in names.split():
        for left in kinds:
            for right in kinds:
                if {left, right} & {"array", "array32", "mask"}:
                    try:
                        results = run(t, [(name, left, right)])
                    except Exception:  # As PyTorch or NumPy, without compiling
                        continue
                    if name.startswith("i") and "numpy" in left:  # `y += x` of an array `y` of NumPy
                        refused.append((name, left, right))
                    else:
                        cases.append((name, left, right))
                        want += results
    torch._dynamo.reset()
    got = torch.compile(run, backend="eager", fullgraph=True)(t, cases)
    for case, results, wanted in zip(cases, got, want, strict=True):
        for a, b in zip(results, wanted, strict=True):
            assert type(a) is type(b), case
            if isinstance(a, torch.Tensor):
                torch.testing.assert_close(a, b, equal_nan=True, msg=f"{case}: {a!r} {b!r}")  # To rounding: `ndarray / x`
            else:
                assert onp.array_equal(a, b), (case, a, b)
    assert len(refused) == 21
    for case in refused:
        torch._dynamo.reset()
        with pytest.raises(Exception, match="y = y \\+ x"):  # (A TypeError, in an error of `torch._dynamo`)
            torch.compile(run, backend="eager", fullgraph=True)(t, [case])

    def olds(t):  # What `y` holds after `y = x; x op= t`: as it was, for each operator, as for NumPy's numbers
        ys = []
        for name in "iadd isub imul itruediv ipow imatmul ifloordiv imod iand ior ixor ilshift irshift".split():
            x = np.adopt(t.clone())
            y = x
            getattr(operator, name)(x, t)
            ys.append(y)
        return ys

    t = torch.tensor([[6, 3], [4, 5]])
    torch._dynamo.reset()
    for f in (olds, torch.vmap(olds), torch.compile(olds, backend="eager", fullgraph=True)):
        assert all(torch.equal(y, t) for y in f(t))


def test_numpy_and_nested_compiles_under_torch_compile():
    """
    `x.numpy()` of an array, and a function of NumPy itself of arrays that need derivatives in a compiled function that
    another one calls, give what they give without compiling: also as the first compiled functions of a process, since
    `torch.compile()` and `nn.Module.compile()` prepare `torch._dynamo` for arrays as they are called.
    """
    if not torch._dynamo.is_dynamo_supported():
        pytest.skip("torch.compile() does not work with this Python")
    from torch._dynamo.variables import misc
    from torch._dynamo.variables.builtin import BuiltinVariable
    from torch._dynamo.variables.torch_function import TensorWithTFOverrideVariable

    from aerosandbox.numpy import _torch

    def arrays():
        x = torch.tensor([0.5, 1.0, 2.5], dtype=torch.float64, requires_grad=True)
        return np.adopt(x), np.adopt(torch.tensor([4.0, 5.0, -7.0], dtype=torch.float64))

    class Outer(torch.nn.Module):
        def forward(self, x, y):
            return onp.outer(x, y).sum()

    def numpy_of(x, y):
        return torch.as_tensor(x.detach().numpy() * 2).sum() + (x * y).sum()

    def nested(x, y):
        return inner(x, y).sum() * 2

    def as_in_a_new_process():  # Without the changes of `torch._dynamo`, which `torch.compile()` makes as it is called
        torch._dynamo.reset()
        for cls, name in patched:
            setattr(cls, name, getattr(cls, name).original)
        _torch._send_setitem_here.done = False  # ty: ignore[missing-attribute]

    inner: Callable = lambda x, y: onp.outer(x, y) + 0
    patched = [(TensorWithTFOverrideVariable, "mp_ass_subscript_impl"), (misc.NumpyVariable, "call_function")]
    patched.append((BuiltinVariable, "_handle_insert_op_in_graph"))
    for cold in (False, True):
        for f in (numpy_of, nested, Outer()):
            want_x, y = arrays()
            want = f(want_x, y)
            try:
                if cold:
                    as_in_a_new_process()
                if isinstance(f, torch.nn.Module):
                    f.compile(backend="eager")
                    compiled = f
                else:
                    inner = torch.compile(lambda x, y: onp.outer(x, y) + 0, backend="eager")
                    compiled = torch.compile(f, backend="eager")
                x, y = arrays()
                got = compiled(x, y)
                assert type(got) is type(want) and torch.equal(got, want)
                assert torch.equal(torch.autograd.grad(got, x)[0], torch.autograd.grad(want, want_x)[0])
            finally:
                _torch._send_setitem_here()
    torch._dynamo.reset()

    # A reload of AeroSandbox's module, as by IPython's `%autoreload`, leaves `torch.compile()` as it is
    reload = "import importlib, torch, aerosandbox.numpy._torch as t; f = torch.compile; importlib.reload(t); "
    run = "assert torch.compile is f and f(lambda x: x + 1, backend='eager')(torch.ones(1)) == 2"
    subprocess.run([sys.executable, "-c", reload + run], check=True)


def test_library_under_torch_compile():
    """
    Functions of AeroSandbox give under `torch.compile()` what they give without it, where PyTorch 2.16 raised an error
    of its own (`x = np.asarray(x)` of a tensor that it was given, with a graph break after it; an array of objects;
    `np.reshape(a, -1)` and a read-only array of NumPy, as `Wing.volume()` keeps, which it also makes writable), or
    gave wrong values without one (`a[..., ::-1]` of an array of NumPy with three axes; `a @ x` and `a[i]` of an array
    `a` of NumPy and a tensor; the precision of `np.float64(1.5) / i` of integers; `locals()` after a graph break); and
    where `torch.func.grad()` in `np.gradient_of()` could not trace NumPy.
    """
    if not torch._dynamo.is_dynamo_supported():
        pytest.skip("torch.compile() does not work with this Python")
    from aerosandbox.geometry.airfoil.airfoil_families import get_kulfan_coordinates
    from aerosandbox.geometry import wing as wing_module
    from aerosandbox.library.propulsion_electric import mass_wires
    from aerosandbox.test_batches import airfoil

    def wires(length):
        torch._dynamo.graph_break()
        return mass_wires(length, max_current=100, allowable_voltage_drop=1, return_dict=True)

    x = onp.array([0.0, 0.3, 1.0])
    foil = airfoil()
    wing = asb.Wing(xsecs=[asb.WingXSec(chord=1.0, airfoil=foil), asb.WingXSec(xyz_le=[0.2, 4, 0.3], chord=0.5, airfoil=foil)])
    matrix = onp.array([[1.0, 2.0], [3.0, 4.0]])
    cases = {
        "np.asarray(f)": lambda f: np.integrate_discrete_intervals(f, x),
        "array of objects": lambda x0: np.finite_difference_coefficients(x, x0, 2),
        "np.reshape(a, -1)": lambda v: np.adopt(v) * np.reshape(onp.ones((2, 2)), -1),
        "read-only cache": lambda v: np.adopt(v) * wing.volume(),
        "a[..., ::-1]": lambda v: np.adopt(v) * get_kulfan_coordinates(
            onp.full((2, 1, 3), -0.2), onp.full((2, 1, 3), 0.2), n_points_per_side=5
        ),
        "locals()": wires,
        "a @ x, a[i]": lambda v: matrix @ (np.adopt(v) * x[:2]) + matrix[np.adopt(torch.tensor([1, 0]))][0],
        "np.float64(1.5) / i": lambda v: onp.float64(1.5) / np.adopt(torch.tensor([1, 2])),  # In double precision
        "np.gradient_of()": lambda v: np.gradient_of(lambda x: x**3 * v, np.adopt(v)),
    }
    inputs = {"np.asarray(f)": torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64)}
    for case, f in cases.items():
        torch._dynamo.reset()
        value = inputs.get(case, torch.tensor(0.2, dtype=torch.float64))
        want, got = f(value.requires_grad_()), torch.compile(f, backend="eager")(value)
        want, got = (want, got) if isinstance(want, dict) else ({"": want}, {"": got})
        assert list(got) == list(want), case
        for k, v in want.items():
            if isinstance(v, torch.Tensor):
                have = got[k]
                torch.testing.assert_close(have, v, msg=f"{case}: {k}")
                assert isinstance(have, torch.Tensor) and have.requires_grad == v.requires_grad, (case, k)
    assert not any(a.flags.writeable for a in wing_module._CACHE.values())
