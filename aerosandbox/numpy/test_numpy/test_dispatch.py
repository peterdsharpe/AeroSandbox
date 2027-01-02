import collections
import copy
import pickle

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision

NUMBERS = [
    5,
    5.0,
    onp.float64(5),
    onp.array([1, 2, 3]),
    [onp.array(5), onp.array(7)],
    {"a": (1, "text", None)},
    [[1] * 10] * 10,
]


@pytest.mark.parametrize("x", NUMBERS)
def test_numbers(x):
    assert np.library_of(x) is None
    assert not np.is_symbolic(x)
    assert np.get_value(x) is x
    assert not np.needs_derivatives(x)  # It raised a `ModuleNotFoundError`


def test_unknowns():
    x = asb.Opti().variable(init_guess=[1, 2, 3])
    pair = collections.namedtuple("Pair", "a b")
    assert np.library_of(pair(1, 2)) is None  # Seen with numbers first, as a tuple holds unknowns later
    for y in (x, [1, x], (x, x), pair(1, x), {"a": [[1], [x[0]]]}, cas.MX(3), [1.0, cas.MX(3)]):
        assert np.library_of(y) == "unsolved"
        assert np.is_symbolic(y)
    assert np.needs_derivatives(x)
    assert np.get_value(2 * x) == pytest.approx([2, 4, 6])


def test_pytorch():
    torch = pytest.importorskip("torch")
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    for y in (x, [1, x], {"a": [[1], [x[0]]]}, torch.nn.Parameter(x)):
        assert np.library_of(y) == "torch"
        assert not np.is_symbolic(y)
    assert np.get_value(x) == pytest.approx([1, 2])
    assert np.needs_derivatives(x) and not np.needs_derivatives(x.detach())
    # Its types as NumPy takes them, too: PyTorch read a string as a device
    for dtype in ("float32", onp.float32, torch.float32):
        assert np.change_precision(x, dtype).dtype == torch.float32

    @torch.vmap
    def f(x):
        assert np.is_symbolic(x)
        return x

    f(x)


@pytest.mark.parametrize("library", ["numpy", "torch", "jax", "opti"])
def test_scan(library):
    """The loop of `scan()`, with a carry of several arrays and with `xs=None`: as in Python, and in JAX as `lax.scan`."""
    from aerosandbox.numpy._dispatch import scan

    def legendre(x):  # P_n(x) upwards, with a carry of two arrays, and their sum by a loop without `xs`
        def step(carry, n):
            following = ((2 * n + 1) * x * carry[1] - n * carry[0]) / (n + 1)
            return (carry[1], following), following

        (_, last), P = scan(step, (1 + 0 * x, x), list(range(1, 60)))
        total, nothing = scan(lambda c, _: ([c[1], c[0] + c[1] / 2], None), [0, 1], length=5)
        return last, P, total

    def legendre_by_loop(x):
        P = [1 + 0 * x, x]
        for n in range(1, 60):
            P.append(((2 * n + 1) * x * P[n] - n * P[n - 1]) / (n + 1))
        return P[-1], P[2:]

    x = onp.linspace(-1, 1, 7)
    last, P = legendre_by_loop(x)
    assert last == pytest.approx(onp.polynomial.legendre.legval(x, [0] * 60 + [1]), abs=1e-12)
    if library == "jax":
        jax = pytest.importorskip("jax")
        with jax_in_double_precision():
            jaxpr = str(jax.make_jaxpr(lambda x: legendre(x)[0])(x))
            assert "scan" in jaxpr and len(jaxpr.splitlines()) < 50  # One step, not 59
            computed = jax.jit(legendre)(x)
            assert computed[1].shape == (59, 7)  # Stacked
            assert jax.grad(lambda x: jax.numpy.sum(legendre(x)[0]))(x).shape == (7,)
        assert onp.asarray(computed[0]) == pytest.approx(last, rel=1e-14, abs=1e-14)
        assert onp.asarray(computed[1]) == pytest.approx(onp.array(P), rel=1e-14, abs=1e-14)
        assert onp.asarray(computed[2]) == pytest.approx([1.8125, 2.03125])
        return
    if library == "torch":
        torch = pytest.importorskip("torch")
        x = np.adopt(torch.tensor(x, requires_grad=True))
    elif library == "opti":
        x = asb.Opti().variable(init_guess=x)
    computed = legendre(x)
    assert np.library_of(computed[0]) == (None if library == "numpy" else "unsolved" if library == "opti" else library)
    last, P = legendre_by_loop(x)  # Exactly the same operations
    assert onp.array_equal(np.get_value(computed[0]), np.get_value(last))
    assert all(onp.array_equal(np.get_value(a), np.get_value(b)) for a, b in zip(computed[1], P, strict=True))
    assert computed[2] == [1.8125, 2.03125]


def test_tensors_of_users_stay_as_they_are():
    """Results are of our own class, but the tensors that they come from are not turned into it."""
    torch = pytest.importorskip("torch")
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    weights = torch.ones(2)
    results = [np.asarray(x), np.moveaxis(x, 0, 0), *np.broadcast_arrays(x, weights)]
    results += [
        np.sum(x * np.asarray(weights)),
        np.maximum(x, weights),
        x[:1] + results[0],
    ]
    assert all(type(y) is type(results[0]) is not torch.Tensor for y in results)
    sum(np.sum(y) for y in results).backward()  # ty: ignore[missing-union-attribute]  # sum() of none is 0
    assert all(type(y) is torch.Tensor for y in (x, weights, x.grad))
    assert x.is_leaf


def test_tensors_pickle_as_plain_tensors(tmp_path):
    """So that `torch.load()` reads a file without AeroSandbox, also with `weights_only=True`. Objects store them again."""
    torch = pytest.importorskip("torch")
    x = np.sin(torch.tensor([1.0, 2.0]))
    assert type(x) is not torch.Tensor
    assert b"aerosandbox" not in pickle.dumps(x)
    torch.save({"x": x}, tmp_path / "x.pt")
    loaded = torch.load(tmp_path / "x.pt", weights_only=True)["x"]
    assert type(loaded) is torch.Tensor and torch.equal(loaded, x)
    op_point = pickle.loads(pickle.dumps(asb.OperatingPoint(velocity=torch.tensor([10.0, 20.0]))))
    assert type(op_point.velocity) is type(x)  # With NumPy's rules for indexing, as before
    assert type(copy.copy(x)) is type(x) and torch.equal(copy.copy(x), x)
    leaf = np.sin(torch.tensor([1.0, 2.0])).requires_grad_()
    for copied in (copy.copy(leaf), copy.deepcopy(leaf)):  # A new leaf, as PyTorch copies one
        assert type(copied) is type(x) and copied.is_leaf and copied.requires_grad
    assert type(pickle.loads(pickle.dumps(torch.nn.Parameter(x)))) is torch.nn.Parameter


def test_what_pytorch_computes_from_results_keeps_their_class():
    """
    Also PyTorch's own functions and modules: their results index as NumPy does, as the guide "Gradients with PyTorch and
    JAX" says, and `as_subclass(torch.Tensor)` gives a plain tensor for code that relies on PyTorch's rules.
    """
    torch = pytest.importorskip("torch")
    x, plain = np.sin(torch.ones(2, 3, 4)), torch.ones(2, 3, 4)
    network = torch.nn.Linear(4, 2)
    results = [x * plain, plain * x, x.sum(-1), x.to(torch.float64), np.stack([x, plain]), torch.stack([x, plain])]
    assert all(type(y) is type(x) for y in [*results, torch.sin(x), network(x)])
    assert tuple(network(x)[0, :, [0, 1]].shape) == (2, 3)  # As in NumPy
    assert tuple(network(x.as_subclass(torch.Tensor))[0, :, [0, 1]].shape) == (3, 2)  # As in PyTorch


def test_library_of_numbers_with_derivatives(monkeypatch):
    """Inside `run_with_stability_derivatives()`, an analysis gets numbers with derivatives: none of them counts as plain."""
    wing = asb.Wing(symmetric=True, xsecs=[asb.WingXSec([0, 0, 0], 1.0), asb.WingXSec([0, 2, 0], 1.0)])
    analysis = asb.VortexLatticeMethod(
        asb.Airplane(wings=[wing]),
        asb.OperatingPoint(velocity=10, alpha_deg=3),
        spanwise_resolution=2,
        chordwise_resolution=2,
    )
    run, seen = asb.VortexLatticeMethod.run, []

    def spy(self, *args, **kwargs):
        seen.append(self.op_point.alpha_deg)
        return run(self, *args, **kwargs)

    monkeypatch.setattr(asb.VortexLatticeMethod, "run", spy)
    analysis.run_with_stability_derivatives(beta=False, p=False, q=False, r=False)
    with_derivatives = [x for x in seen if not isinstance(x, (int, float, onp.ndarray, onp.number))]
    assert with_derivatives
    assert all(np.library_of(x) is not None and not np.is_number(x) for x in with_derivatives)


def test_is_number():
    """Only then may a formula use the value to leave something out."""
    x = asb.Opti().variable(init_guess=0)
    for y in (0, 1.5, onp.zeros(3), [1, (2, onp.ones(2))], {"a": None}):
        assert np.is_number(y)
    for y in (x, [0, x], {"a": (x,)}):
        assert not np.is_number(y)

    torch = pytest.importorskip("torch")
    assert not np.is_number(torch.zeros(1))
    assert not np.is_number([0, {"a": torch.zeros(1)}])


def test_known_value():
    """It must not depend on the initial guess: most of these have the same value there as elsewhere."""
    opti = asb.Opti()
    x, p = opti.variable(init_guess=0.0), opti.parameter(4.0)
    y = opti.variable(init_guess=3, log_transform=True)
    v = opti.variable(init_guess=[1, 1])
    for known, value in [
        (3.0, 3),
        (x - x, 0),
        (0.7 * x - 0.5 * x - 0.2 * x, 0),
        (y * np.tand(5) * np.cosd(5) - y * np.sind(5), 0),
        (np.sin(x) - np.sin(x), 0),
        (x**2 < 0, False),
        (np.array([v - v, 3 + 0 * v]), [[0, 0], [3, 3]]),
    ]:
        assert np.known_value(known) == pytest.approx(onp.array(value), abs=1e-12)
    tiny = opti.variable(init_guess=1, scale=1e-13)
    parts = np.split(np.concatenate([v, v]), 2)
    assert np.known_value(parts[0] - parts[1]) == pytest.approx([0, 0])
    halves = np.split(np.array([x, y]), 2)
    assert np.known_value(halves[0] - halves[0]) == pytest.approx([0])
    for unknown in (
        halves[0] - halves[1],
        tiny,
        5 + 1e-13 * x,
        x / 1e13,
        onp.nan * x,
        x,
        p,
        v[0] - v[1],
        x > 1,
        np.floor(x),
        np.where(x > 1, 1, 0),
        np.maximum(x - 1, 0),
        np.array([x, 3]),
        np.interp(x, [1, 2], [0, 1]),
    ):
        assert np.known_value(unknown) is None

    torch = pytest.importorskip("torch")
    assert np.known_value(torch.tensor(2.0)) == 2


def test_known_value_looks_at_the_last_steps_only(monkeypatch):
    """So it is fast after a long calculation, too, as in a trajectory."""
    from aerosandbox.optimization import _casadi_engine

    x = y = asb.Opti().variable(init_guess=1)
    for _ in range(1000):
        y = y + 0.001 * np.sin(y) * x
    n_steps = []
    translate = _casadi_engine._translate
    monkeypatch.setattr(
        _casadi_engine, "_translate", lambda n: n_steps.append(n) or translate(n)
    )
    assert np.known_value(y - y) == 0
    assert np.known_value(y - x) is None
    assert 0 < len(n_steps) <= 400


def test_hold_at_makes_the_choices_of_a_trace_at_its_reference(jax_with_double_precision):
    """Under `jax.jit()`, `hold()` has no values: with `np.hold_at()`, it chooses at the reference, and holds it."""
    from aerosandbox.numpy._dispatch import hold

    jax = jax_with_double_precision

    def f(x):
        sign = hold(lambda x: np.where(x < 0, -1.0, 1.0), x, message="the sign")
        root_is_last = hold(lambda x: np.where(x < 0, 1.0, 0.0), x, message="the root")
        # A structure from a value, which a formula (traced) can't decide: another result, to see which path it took
        return sign * x**2 + root_is_last if np.library_of(sign) is None else 0 * x

    x = jax.numpy.asarray(-2.0)
    assert float(jax.jit(f)(x)) == 0  # Without a reference: the formula
    assert float(jax.jit(np.hold_at(f, -3.0))(x)) == float(f(-2.0)) == -3  # As with numbers
    assert float(jax.jit(np.hold_at(f, 3.0))(x)) == 4  # Held at the reference, as an `Opti` at its initial guess
    assert float(np.hold_at(f, 3.0)(x)) == -3  # With values, by them
    assert float(jax.jit(jax.grad(np.hold_at(f, -3.0)))(x)) == 4


def test_old_name():
    x = asb.Opti().variable(init_guess=1)
    with pytest.warns(DeprecationWarning, match="is_symbolic"):
        assert np.is_casadi_type(x)
    with pytest.warns(DeprecationWarning):
        assert np.is_casadi_type([1, {"a": cas.MX.sym("x")}])
    with pytest.warns(DeprecationWarning):
        assert not np.is_casadi_type([1, x], recursive=False)
    with pytest.warns(DeprecationWarning):
        assert not np.is_casadi_type(onp.ones(2))


def test_unknowns_are_not_matrices_of_casadi():
    """
    They have NumPy's shapes, so code that treats CasADi's matrices in a way of its own, such as NeuralFoil's, must not
    take them for these, also after a solve. CasADi's own functions take them. To leave out constant residuals, as some
    scripts from before version 5 did with `isinstance(r, casadi.MX)`, ask `np.is_symbolic(r)`.
    """
    asb.Opti().solve(verbose=False)
    opti = asb.Opti()
    x = opti.variable(init_guess=[1, 2])
    residuals = [x[0] - 3, 0.0, x[1] * x[0] - 6]
    opti.subject_to([r == 0 for r in residuals if np.is_symbolic(r)])
    assert opti.ng == 2
    assert opti.solve(verbose=False)(x) == pytest.approx([3, 2])

    assert not isinstance(x, (cas.MX, onp.ndarray, cas.DM, cas.SX, float))
    assert cas.vertcat(x, x[0]).shape == (3, 1)
    s = cas.MX.sym("s")  # A slope by CasADi, as scripts from before version 5 write it, in a constraint and with constants
    slope = cas.Function("slope", [s], [cas.gradient(s**2, s)])
    opti = asb.Opti()
    y = opti.variable(init_guess=5)
    opti.subject_to([slope(y) == 3, cas.vertcat(y, 2 * y) <= cas.MX([10, 20])])
    assert opti.solve(verbose=False)(y) == pytest.approx(1.5)
    for y in (copy.copy(x), copy.deepcopy([x])[0], 2 * x):
        assert type(y) is type(x)
    with cas.global_pickle_context():
        saved = pickle.dumps(2 * x)
    with cas.global_unpickle_context():
        assert np.shape(pickle.loads(saved)) == (2,)


def test_is_iterable():
    assert np.is_iterable([1]) and np.is_iterable("text")
    assert np.is_iterable(onp.array([1]))
    assert not np.is_iterable(5) and not np.is_iterable(onp.array(5))


def test_stub_has_every_name():
    """
    Type checkers read `__init__.pyi` in place of `__init__.py`, so it must be current and name all that is here. Its
    signatures follow NumPy's and SciPy's (older NumPy lacks some), so a new one is made and compared only with the
    versions that made it.
    """
    import ast
    import importlib
    import types
    from pathlib import Path

    from aerosandbox.numpy import _make_stub

    folder = Path(np.__file__).parent
    stub = (folder / "__init__.pyi").read_text(encoding="utf-8")
    if _make_stub._header("").partition("\n")[0] == stub.partition("\n")[0]:  # The same versions
        assert stub == _make_stub.make_stub(), "Run `python -m aerosandbox.numpy._make_stub`"
        linalg = (folder / "_linalg.pyi").read_text(encoding="utf-8")
        assert linalg == _make_stub.make_linalg_stub()

    named = set()
    for node in ast.parse(stub).body:
        if isinstance(node, ast.ImportFrom) and node.names[0].name == "*":
            module = importlib.import_module(str(node.module))
            named |= set(getattr(module, "__all__", vars(module)))
        elif isinstance(node, ast.ImportFrom):
            named |= {alias.asname for alias in node.names}
        elif isinstance(node, ast.FunctionDef):
            named.add(node.name)
    missing = {
        name
        for name in dir(np)
        if not name.startswith("_")
        and not (  # Submodules, which type checkers find as files
            isinstance(getattr(np, name), types.ModuleType)
            and getattr(np, name).__name__.startswith("aerosandbox.numpy.")
        )
    } - named
    assert not missing
