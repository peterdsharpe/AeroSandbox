import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.modeling.black_box import black_box
import casadi as cas
import pytest
import sys
import math
import warnings
from typing import Any


def test_black_box_arguments():
    """It takes the same positional and keyword arguments, and defaults, as the function."""

    def function(a, b, c=5, d=6):
        return a + 10 * b + 100 * c + 1000 * d

    wrapped = black_box(function)
    for args, kwargs in [
        ((1, 2), {}),
        ((1, 2, 3, 4), {}),
        ((1,), {"b": 2}),
        ((1, 2), {"d": 3}),
        ((), {"d": 1, "c": 2, "b": 3, "a": 4}),
    ]:
        assert float(wrapped(*args, **kwargs)) == function(*args, **kwargs)

    # This used to say "from 0 to 4".
    with pytest.raises(TypeError, match="too many"):
        wrapped(1, 2, 3, 4, 5)
    with pytest.raises(TypeError, match="'b'"):
        wrapped(1)
    with pytest.raises(TypeError, match="'a'"):
        wrapped(1, 2, a=3)


def test_black_box_unknown_keyword_arguments():
    """A typing error in the name of an argument must not silently leave its default value."""
    with pytest.raises(TypeError, match="speeed"):
        black_box(lambda x, speed=1: x * speed)(1, speeed=3)


def test_black_box_in_objective_and_constraint():
    """The point of x + y == 10 with the smallest x**2 + y**2, but with x**2 <= 16."""
    wrapped = black_box(lambda x: x**2)

    opti = asb.Opti()
    x = opti.variable(init_guess=3)
    y = opti.variable(init_guess=4)
    opti.minimize(wrapped(x) + wrapped(y))
    opti.subject_to([x + y == 10, wrapped(x) <= 16])
    assert opti.solve(verbose=False)([x, y]) == pytest.approx([4, 6], abs=1e-4)


def test_black_box_in_a_problem_of_each_case_of_a_batch():
    """Under `torch.vmap()`, a problem with a black box solves for each case, as in a loop, where no derivatives are asked."""
    torch = pytest.importorskip("torch")
    wrapped = black_box(lambda x: np.cos(x) + x**2)

    def solve(p):
        opti = asb.Opti()
        x = opti.variable(init_guess=1.0)
        opti.minimize(wrapped(x) - p * x)
        return opti.solve(verbose=False)(x)

    p = torch.tensor([0.5, 1.5], dtype=torch.float64)
    assert torch.vmap(solve)(p).numpy() == pytest.approx([float(solve(q)) for q in p], rel=1e-12)


@pytest.mark.parametrize("fd_method", ["forward", "backward", "central", "smoothing"])
def test_black_box_fd_methods(fd_method):
    """Without second derivatives, all finite-difference methods find the optimum."""
    wrapped = black_box(lambda x: (x - 2) ** 2, fd_method=fd_method)

    opti = asb.Opti()
    x = opti.variable(init_guess=1, lower=-5, upper=5)
    opti.minimize(wrapped(x))

    sol = opti.solve(verbose=False, exact_hessian=False)
    assert sol(x) == pytest.approx(2, abs=1e-4)


@pytest.mark.parametrize("fd_method", ["central", "smoothing", "smoothed"])
def test_black_box_second_derivatives(fd_method):
    x = cas.MX.sym("x")
    y = black_box(lambda x: math.exp(-x) + (x - 2) ** 2, fd_method=fd_method)(x)
    hessian = cas.Function("hessian", [x], [cas.hessian(y, x)[0]])
    assert float(hessian(1.0)) == pytest.approx(2 + math.exp(-1), rel=1e-3)


@pytest.mark.parametrize("scale", [1e-4, 1, 1e4])
@pytest.mark.parametrize("with_jacobian", [False, True])
def test_black_box_step_does_not_depend_on_scale(scale, with_jacobian):
    """
    For second derivatives, the finite-difference step used to be multiplied by the `scale` of the
    variable: with a scale of 1e4, a step of 1e-3 became 10, and up to 1000 for the last refinement.
    """
    points = []

    def function(shape, V):
        points.append(V)
        return np.sum(shape**2) * V**3

    def jacobian(shape, V):
        points.append(V)
        return 2 * shape * V**3, 3 * np.sum(shape**2) * V**2

    opti = asb.Opti()
    V = opti.variable(init_guess=20, scale=scale)
    wrapped = black_box(
        function,
        n_in=[2, 1],
        fd_step=1e-3,
        jacobian=jacobian if with_jacobian else None,
    )
    opti.minimize(wrapped(np.array([0.6, 0.8]), V))
    hessian = cas.Function("hessian", [opti.x], [cas.hessian(opti.f, opti.x)[0]])

    assert float(hessian(20 / scale)) / scale**2 == pytest.approx(6 * 20, rel=1e-2)
    assert np.max(np.abs(np.array(points) - 20)) < 0.2


@pytest.mark.parametrize("log_transform", [False, True])
def test_black_box_of_a_small_variable(log_transform):
    """
    Finite differences must not leave the domain of a function of a small variable, such as the
    thickness of a skin. The optimum is at 0.1 mm.
    """

    def function(thickness):
        assert thickness > 0
        return thickness / 1e-4 + 2 * (1e-4 / thickness) ** 0.5

    opti = asb.Opti()
    thickness = opti.variable(
        init_guess=2e-4,
        lower=None if log_transform else 5e-6,
        log_transform=log_transform,
    )
    opti.minimize(black_box(function)(thickness))
    assert opti.solve(verbose=False)(thickness) == pytest.approx(1e-4, rel=1e-3)


def test_black_box_of_a_large_variable():
    """
    CasADi's default step has to grow with a large variable, such as a pressure. Otherwise, the second
    derivatives drown in rounding errors, and this takes 34 iterations.
    """
    opti = asb.Opti()
    pressure = opti.variable(init_guess=3e5, lower=5e3)
    opti.minimize(black_box(lambda p: math.log(p / 1e5) ** 2)(pressure))
    sol = opti.solve(verbose=False)
    assert sol(pressure) == pytest.approx(1e5, rel=1e-3)
    assert sol.iterations < 15


def test_black_box_without_reference_to_wrapper():
    """
    The wrapped function used to be deleted while the optimization problem still needed it, with
    the error "Callback object has been deleted".
    """

    def model(x):
        return black_box(lambda x: (x - 3) ** 2)(x)  # Returns only an expression

    opti = asb.Opti()
    x = opti.variable(init_guess=0)
    opti.minimize(model(x))
    assert opti.solve(verbose=False)(x) == pytest.approx(3, abs=1e-4)


def hs100(x):
    """
    Problem 100 of Hock & Schittkowski, "Test Examples for Nonlinear Programming Codes" (1981), in
    plain Python: the objective, and four constraints that must be >= 0. The optimum is 680.6300573.
    """
    a, b, c, d, e, f, g = x
    return (
        (a - 10) ** 2
        + 5 * (b - 12) ** 2
        + c**4
        + 3 * (d - 11) ** 2
        + 10 * e**6
        + 7 * f**2
        + g**4
        - 4 * f * g
        - 10 * f
        - 8 * g,
        127 - 2 * a**2 - 3 * b**4 - c - 4 * d**2 - 5 * e,
        282 - 7 * a - 3 * b - 10 * c**2 - d + e,
        196 - 23 * a - b**2 - 6 * f**2 + 8 * g,
        -4 * a**2 - b**2 + 3 * a * b - 2 * c**2 - 5 * f + 11 * g,
    )


def hs100_jacobian(x):
    a, b, c, d, e, f, g = x
    return [
        [
            2 * (a - 10),
            10 * (b - 12),
            4 * c**3,
            6 * (d - 11),
            60 * e**5,
            14 * f - 4 * g - 10,
            4 * g**3 - 4 * f - 8,
        ],
        [-4 * a, -12 * b**3, -1, -8 * d, -5, 0, 0],
        [-7, -3, -20 * c, -1, 1, 0, 0],
        [-23, -2 * b, 0, 0, 0, -12 * f, 8],
        [-8 * a + 3 * b, -2 * b + 3 * a, -4 * c, 0, 0, -5, 11],
    ]


@pytest.mark.parametrize("jacobian", [None, hs100_jacobian])
def test_black_box_vectors_and_jacobian(jacobian):
    """
    A vector input and a vector output reach the published optimum of a standard problem.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=np.array([2.0, 2, 0, 4, -0.5, 1, 1.5]))
    outputs = black_box(hs100, n_in=[7], n_out=5, jacobian=jacobian)(x)
    opti.minimize(outputs[0])
    opti.subject_to(outputs[1:] >= 0)
    # Second derivatives by finite differences alone take many calls
    sol = opti.solve(verbose=False, exact_hessian=jacobian is not None)

    assert sol(outputs[0]) == pytest.approx(680.6300573, rel=1e-7)


@pytest.mark.parametrize("source", ["finite differences", "jacobian", "torch"])
def test_black_box_derivatives_of_several_arguments(source):
    """First and second derivatives are the same as those of the traced function. From PyTorch, they are exact."""
    if source == "torch":
        pytest.importorskip("torch")

    def function(shape, alpha, scale=2.0):
        return [np.sum(shape**2) * alpha * scale, np.sin(shape[0]) * alpha**2]

    def jacobian(shape, alpha, scale):
        return (
            np.array([2 * shape * alpha * scale, [np.cos(shape[0]) * alpha**2, 0, 0]]),
            [np.sum(shape**2) * scale, 2 * np.sin(shape[0]) * alpha],
            [np.sum(shape**2) * alpha, 0],
        )

    wrapped = black_box(
        function,
        n_in=[3, 1, 1],
        n_out=2,
        jacobian=jacobian if source == "jacobian" else None,
        library="torch" if source == "torch" else None,
    )
    shape, alpha = cas.MX.sym("shape", 3), cas.MX.sym("alpha")
    x = cas.vertcat(shape, alpha)

    def derivatives(outputs):
        return cas.Function(
            "derivatives",
            [shape, alpha],
            [cas.jacobian(outputs, x), cas.hessian(outputs[0] * outputs[1], x)[0]],
        )([0.3, 0.7, -1.0], 1.4)

    for actual, expected in zip(
        derivatives(wrapped(shape, alpha=alpha)),
        derivatives(cas.vertcat(*function(shape, alpha))),
    ):
        tolerance = {"finite differences": 1e-3, "jacobian": 1e-6, "torch": 1e-14}
        np.testing.assert_allclose(actual, expected, atol=tolerance[source])


@pytest.mark.parametrize("jacobian", [None, lambda v: 0.06 * v**2 - 50 / v**2])
def test_black_box_of_scalars_works_elementwise(jacobian):
    """Called with a vector, a function of scalars is applied to each element, as in 4.2.12."""
    wrapped = black_box(lambda v: 0.02 * float(v) ** 3 + 50 / v, jacobian=jacobian)
    speeds = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(wrapped(speeds), 0.02 * speeds**3 + 50 / speeds)

    opti = asb.Opti()
    speeds = opti.variable(init_guess=5, shape=4, lower=1, upper=20)
    opti.minimize(np.sum(wrapped(speeds)))
    sol = opti.solve(verbose=False)
    np.testing.assert_allclose(sol(speeds), (50 / 0.06) ** 0.25, rtol=1e-5)


@pytest.mark.parametrize(
    "function, options, x, message",
    [
        (lambda x: [x, x], {}, 1.0, "returned 2 numbers, but `n_out` is 1"),
        (lambda x: None, {}, 1.0, "`function` must return numbers, but returned None"),
        (lambda x: x, {"n_in": [3]}, np.ones(2), "'x' has length 2, .* length of 3"),
        (lambda x: x, {"n_out": 3}, np.ones(3), "'x' has length 3, .* length of 1"),
        (lambda x: x, {"n_in": 3}, np.ones(3), r"takes 1 argument\(s\), but .* for 3"),
        (
            lambda x: np.sum(x),
            {"n_in": [3], "jacobian": lambda x: np.ones(2)},
            np.ones(3),
            r"shape \(1, 3\) for argument 0 of the function, but returned one of shape \(2,\)",
        ),
        (
            lambda x, a=1: np.sum(x) * a,
            {"n_in": [3, 1], "jacobian": lambda x, a: np.ones(3)},
            np.ones(3),
            "one array for each of the 2 arguments",
        ),
        (
            lambda x, a=1: np.sum(x) * a,
            {"n_in": [3, 1], "jacobian": lambda x, a: (np.ones(3), None)},
            np.ones(3),
            "`jacobian` must return numbers",
        ),
    ],
)
def test_black_box_error_messages(function, options, x, message):
    wrapped = black_box(function, **options)
    with pytest.raises((RuntimeError, ValueError), match=message):
        wrapped(x)
        variable = cas.MX.sym("variable", len(x))
        cas.Function("f", [variable], [cas.jacobian(wrapped(variable), variable)])(x)


def test_black_box_of_a_pytorch_network():
    """
    A network of PyTorch, in float32 and with weights that need gradients, as a constraint on many points: its derivatives
    are exact, and only those of each point with itself are in the problem.
    """
    torch = pytest.importorskip("torch")

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = torch.nn.Parameter(torch.tensor([1.0, 2.0]))

        def forward(self, x, p, scale):
            return scale * torch.sum(self.weights * (x - p) ** 2)

    network = Network()
    assert network.weights.dtype == torch.float32 and network.weights.requires_grad
    wrapped = black_box(network, n_in=[2, 1, 1], library="torch")

    n = 300
    opti = asb.Opti()
    x = opti.variable(init_guess=np.zeros((n, 2)))
    p = opti.parameter(np.linspace(0, 1, n))
    error = wrapped(x, p, 1.0)
    assert error.shape == (n,)
    opti.minimize(np.sum(error))
    opti.subject_to(x[:, 0] + x[:, 1] == 1)
    sol = opti.solve(verbose=False)
    assert sol.iterations <= 2  # Exact second derivatives of a quadratic
    np.testing.assert_allclose(sol(x[:, 0]), (2 - sol(p)) / 3, atol=1e-6)
    np.testing.assert_allclose(sol(x[:, 1]), (1 + sol(p)) / 3, atol=1e-6)

    # The derivatives that CasADi sees: blocks of 2 by 2 for the 300 points, not a dense matrix
    from aerosandbox.optimization._casadi_engine import to_casadi

    f, symbols = to_casadi(np.sum(error), flat=True), [to_casadi(v, flat=True) for v in (x, p)]
    hessian = cas.hessian(f, symbols[0])[0]
    assert hessian.nnz() == 4 * n
    np.testing.assert_allclose(
        cas.Function("h", symbols, [cas.densify(hessian)])(np.zeros(2 * n), 0)[:4, :4],
        [[2, 0, 0, 0], [0, 4, 0, 0], [0, 0, 2, 0], [0, 0, 0, 4]],
    )

    # Outside of an optimization, it takes NumPy arrays and tensors, and gradients pass through
    np.testing.assert_allclose(wrapped(np.array([1.0, 2.0]), 1.0, 2.0), 4.0)
    tensor = torch.tensor([[1.0, 2.0]], requires_grad=True)
    wrapped(tensor, 1.0, 2.0).sum().backward()
    assert tensor.grad is not None
    np.testing.assert_allclose(tensor.grad, [[0.0, 8.0]])


def test_black_box_of_pytorch_errors_and_memory():
    """A misspelled library, and a function that `vmap()` cannot run, give clear errors. Blocks go with their problems."""
    torch = pytest.importorskip("torch")
    import gc
    import weakref

    from aerosandbox.optimization import _block

    with pytest.raises(ValueError, match='"torch", "jax"'):
        black_box(lambda x: x, library="pytorch")  # ty: ignore[invalid-argument-type]  # Misspelled, on purpose
    wrapped = black_box(lambda x: x if x > 0 else -x, library="torch")
    with pytest.raises(Exception) as error:
        wrapped(np.ones(3))
    assert "torch.where()" in "".join(getattr(error.value, "__notes__", []))

    network = torch.nn.Linear(2, 1)
    opti = asb.Opti()
    x = opti.variable(init_guess=np.zeros((3, 2)))
    # With the last term, one minimum: without it, the minima form a plane, and IPOPT's path to one varied
    opti.minimize(np.sum(black_box(network, n_in=[2], library="torch")(x) ** 2) + 1e-3 * np.sum(x**2))
    opti.solve(verbose=False)
    network = weakref.ref(network)
    del opti, x
    gc.collect()
    assert network() is None

    # A function of CasADi that the user got keeps its blocks, after its problem is gone
    network = torch.nn.Linear(2, 1)
    opti = asb.Opti()
    x = opti.variable(init_guess=np.ones((3, 2)))
    y = np.sum(black_box(network, n_in=[2], library="torch")(x) ** 2)
    y = opti.casadi(y)
    assert opti.casadi(np.ones(3)).shape == (3, 1)  # Numbers, too: this raised where there are blocks
    [symbol] = cas.symvar(y)
    function = cas.Function("f", [symbol], [y, cas.gradient(y, symbol)])
    expected = [r.full() for r in function(np.ones(6))]
    del opti, x, y, symbol, network
    _block.forget_runs()  # Which refer to the network, too
    gc.collect()
    for result, value in zip(function(np.ones(6)), expected):
        np.testing.assert_array_equal(result.full(), value)


def test_black_box_of_jax():
    jax = pytest.importorskip("jax")
    wrapped = black_box(
        lambda x: jax.numpy.sum((x - 1) ** 4) + x[0] * x[1], n_in=[2], library="jax"
    )
    opti = asb.Opti()
    x = opti.variable(init_guess=np.zeros(2))
    opti.minimize(wrapped(x))
    sol = opti.solve(verbose=False)
    assert sol.iterations < 20
    np.testing.assert_allclose(4 * (sol(x) - 1) ** 3 + sol(x)[::-1], 0, atol=1e-8)


@pytest.mark.parametrize("library", ["torch", "jax"])
def test_black_box_with_a_limit_on_its_slope(library):
    """
    A limit on a slope of a black box, with IPOPT's exact Hessian, which needs the third derivatives: the library's own.
    The minimum of x^4 + y^2 with a slope 4 x^3 of at least 4 is at x = 1, y = 0.
    """
    pytest.importorskip(library)
    wrapped = black_box(lambda x: x[0] ** 4 + x[1] ** 2, n_in=[2], library=library)
    opti = asb.Opti()
    x = opti.variable(init_guess=np.array([2.0, 1.0]))
    slope = np.gradient_of(lambda x: wrapped(x), x)
    opti.subject_to(slope[0] >= 4)
    opti.minimize(wrapped(x))
    sol = opti.solve(verbose=False)
    np.testing.assert_allclose(sol(x), [1, 0], atol=1e-7)


def _banded(x):
    return x**2 * np.roll(x, -1) + np.sin(np.roll(x, 1))


def _blocks(x):
    return np.concatenate([np.cumsum(b) * np.prod(np.cos(b)) for b in np.split(x, 3)])


def _branching(x):
    """NaN takes the else branch of a comparison, so it misses these two entries. Their slopes at the guess find them."""
    y = x**2
    y[0] += x[5] if x[5] > 0 else 0.0
    y[2] += max(0.0, x[7])
    return y


@pytest.mark.parametrize("function", [_banded, _blocks, _branching])
def test_black_box_sparsity(function):
    """
    A pattern traced by NaN and slopes at the initial guess holds every nonzero derivative. With it, finite differences
    take one step for each colour, and give the same first and second derivatives as without it.
    """
    n, calls = 30, []

    def counted(x):
        calls.append(1)
        return function(x)

    x0 = np.linspace(0.3, 1.2, n)
    traced: Any = black_box(counted, n_in=[n], n_out=n, sparsity="nan", fd_step_iter=False)
    assert traced.sparsity is None
    opti = asb.Opti()
    traced(opti.variable(init_guess=x0))
    pattern = traced.sparsity
    if function is _branching:
        assert pattern[0, 5] and pattern[2, 7]

    x, lam = cas.MX.sym("x", n), cas.DM(np.linspace(1, 2, n))
    results = []
    for sparsity in [None, pattern]:
        y = black_box(counted, n_in=[n], n_out=n, sparsity=sparsity, fd_step_iter=False)(x)
        calls.clear()
        J = cas.Function("J", [x], [cas.jacobian(y, x)])(x0).full()
        results.append((J, len(calls)))
        H = cas.Function("H", [x], [cas.hessian(cas.dot(lam, y), x)[0]])(x0).full()
        results.append(H)
    (J_dense, calls_dense), H_dense, (J, calls_sparse), H = results

    assert not np.any((J_dense != 0) & ~pattern)
    np.testing.assert_array_equal(J, J_dense)
    np.testing.assert_array_equal(H, H_dense)
    colours = cas.sparsify(cas.DM(pattern.astype(float))).sparsity().uni_coloring().size2()
    assert calls_dense == 1 + 2 * n and calls_sparse == 1 + 2 * colours < calls_dense / 2


def test_black_box_sparsity_with_jacobian():
    """With `jacobian`, each call checks that no derivative lies outside the pattern."""

    def jacobian(x):
        return np.diag(2 * x) + np.diag(np.ones(2), 1)

    pattern = np.eye(3, dtype=bool) | np.eye(3, k=1, dtype=bool)
    x = cas.MX.sym("x", 3)
    for sparsity in [pattern, np.eye(3)]:
        y = black_box(lambda x: x**2 + np.append(x[1:], 0), n_in=[3], n_out=3, jacobian=jacobian, sparsity=sparsity)(x)
        derivatives = cas.Function("J", [x], [cas.jacobian(y, x), cas.hessian(cas.sum1(y), x)[0]])
        if sparsity is pattern:
            J, H = derivatives([1.0, 2.0, 3.0])
            np.testing.assert_array_equal(J, jacobian(np.array([1.0, 2.0, 3.0])))
            np.testing.assert_allclose(H, 2 * np.eye(3), atol=1e-6)
            assert J.nnz() == 5
        else:
            with pytest.raises(RuntimeError, match=r"output 0 by input x\[1\] of 1.0, but `sparsity` says that it is zero"):
                derivatives([1.0, 2.0, 3.0])

    # A traced pattern has no entries for a constant, so its derivatives from `jacobian` are not checked. They used to be.
    wrapped: Any = black_box(
        lambda x, a: a * x**2, n_in=[3, 1], n_out=3, jacobian=lambda x, a: (np.diag(2 * a * x), x**2), sparsity="nan"
    )
    opti = asb.Opti()
    x = opti.variable(init_guess=np.ones(3))
    opti.minimize(np.sum(wrapped(x, 2.0) - 2 * x))
    np.testing.assert_allclose(opti.solve(verbose=False)(x), 0.5, atol=1e-8)
    np.testing.assert_array_equal(wrapped.sparsity, np.eye(3, 4, dtype=bool))


def test_black_box_sparsity_traced_by_nan():
    """
    An input for which the function raises counts for all outputs. A constant input, such as a flag, gets no entries, and
    each of its values its own pattern. A parameter is traced. An input of no effect is one in `opti.check()`, too.
    """

    def function(x, flag):
        if np.any(np.isnan(x[:2])):
            raise ValueError("NaN")
        return np.array([x[0] * flag, x[1] if flag > 0 else x[2]])

    wrapped: Any = black_box(function, n_in=[3, 1], n_out=2, sparsity="nan")
    opti = asb.Opti()
    x = opti.variable(init_guess=np.array([1.0, 2.0, 3.0]))
    wrapped(x, 1.0)
    np.testing.assert_array_equal(wrapped.sparsity, [[1, 1, 0, 0], [1, 1, 0, 0]])
    wrapped(x, -1.0)
    np.testing.assert_array_equal(wrapped.sparsity, [[1, 1, 0, 0], [1, 1, 1, 0]])
    wrapped(x, opti.parameter(2.0))
    np.testing.assert_array_equal(wrapped.sparsity, [[1, 1, 0, 1], [1, 1, 1, 0]])

    for sparsity in [None, "nan"]:
        opti = asb.Opti()
        a, b, c = [opti.variable(init_guess=v) for v in (1.0, 2.0, 3.0)]
        opti.minimize(black_box(lambda a, b, c: a**2 + b**2, sparsity=sparsity)(a, b, c))
        assert ("affect neither" in str(opti.check())) == (sparsity == "nan")

    with pytest.raises(ValueError, match='must be "nan"'):
        black_box(function, sparsity="NaN")
    with pytest.raises(ValueError, match=r"shape .* = \(2, 4\), but has the shape \(2, 3\)"):
        black_box(function, n_in=[3, 1], n_out=2, sparsity=np.ones((2, 3)))
    with pytest.raises(ValueError, match="with `library`"):
        black_box(function, n_in=[3, 1], n_out=2, sparsity="nan", library="torch")


def _polynomial(x):
    return x**5 - 3 * x**3 + 2 * x - 7


def _exp_sin(x):
    return np.array([np.exp(x[0]) * np.sin(x[1]), np.exp(x[0] * x[1])])


@pytest.mark.parametrize(
    "function, n_in, n_out, x0, jacobian, pattern",
    [
        (_polynomial, 1, 1, 1.3, lambda x: 5 * x**4 - 9 * x**2 + 2, None),
        (
            _exp_sin,
            [2],
            2,
            np.array([0.4, 1.1]),
            lambda x: np.array(
                [[np.exp(x[0]) * np.sin(x[1]), np.exp(x[0]) * np.cos(x[1])], np.array([x[1], x[0]]) * np.exp(x[0] * x[1])]
            ),
            None,
        ),
        (
            _banded,
            [30],
            30,
            np.linspace(0.3, 1.2, 30),
            lambda x: np.diag(2 * x * np.roll(x, -1))
            + np.roll(np.diag(x**2), 1, axis=1)
            + np.roll(np.diag(np.cos(np.roll(x, 1))), -1, axis=1),
            np.eye(30, dtype=bool) | np.roll(np.eye(30, dtype=bool), 1, axis=1) | np.roll(np.eye(30, dtype=bool), -1, axis=1),
        ),
    ],
)
def test_black_box_complex_step(function, n_in, n_out, x0, jacobian, pattern):
    """
    The complex step gives first derivatives equal to the exact ones to rounding, with one call for each colour of the
    pattern, as finite differences colour it. Its second derivatives, by central differences of these, are more accurate
    than central differences of central differences.
    """
    calls = []

    def counted(x):
        calls.append(1)
        return function(x)

    n = np.size(x0)
    x, lam = cas.MX.sym("x", n), cas.DM(np.linspace(1, 2, n_out))
    results = {}
    cases: list[tuple[str, dict[str, Any]]] = [
        ("complex", {"fd_method": "complex"}),
        ("central", {"fd_method": "central"}),
        ("of jacobian", {"fd_method": "complex", "jacobian": jacobian}),  # The Hessian by the complex step
    ]
    for name, options in cases:
        y = black_box(counted, n_in=n_in, n_out=n_out, sparsity=pattern, fd_step_iter=False, **options)(x)
        derivatives = cas.Function("D", [x], [cas.jacobian(y, x), cas.hessian(cas.dot(lam, y), x)[0]])
        derivatives(x0)  # The first call also checks the complex step
        calls.clear()
        J = cas.Function("J", [x], [cas.jacobian(y, x)])(x0).full()
        results[name] = J, len(calls), derivatives(x0)[1].full()

    J_exact = np.reshape(jacobian(x0), (n_out, n))
    h = 1e-100  # The exact Hessian, to rounding, by the complex step of the exact Jacobian
    H_exact = np.stack(
        [lam.full()[:, 0] @ np.reshape(jacobian(x0 + 1j * h * e), (n_out, n)).imag / h for e in np.eye(n)], axis=1
    )
    (J, calls_complex, H), (J_central, calls_central, H_central) = results["complex"], results["central"]
    np.testing.assert_allclose(J, J_exact, rtol=4 * np.finfo(float).eps, atol=0)
    assert np.max(np.abs(J_central - J_exact)) > 1e3 * np.max(np.abs(J - J_exact))
    colours = n if pattern is None else cas.sparsify(cas.DM(pattern.astype(float))).sparsity().uni_coloring().size2()
    assert calls_complex == colours and calls_central == 1 + 2 * colours
    assert np.max(np.abs(H - H_exact)) < np.max(np.abs(H_central - H_exact)) / 100
    np.testing.assert_allclose(results["of jacobian"][2], H_exact, rtol=0, atol=1e-14 * np.max(np.abs(H_exact)))


def _real_only(x):
    if np.iscomplexobj(x):
        raise TypeError("real numbers only")
    return x**2


@pytest.mark.filterwarnings("ignore::numpy.exceptions.ComplexWarning")
@pytest.mark.parametrize(
    "function, message",
    [
        (lambda x: x * np.abs(x), "drops the imaginary part"),  # The modulus of a complex number
        (lambda x: np.real(x) ** 3, "drops the imaginary part"),
        (lambda x: np.real_if_close(x) ** 3, "drops the imaginary part"),  # A comparison of the imaginary part
        (lambda x: np.sign(x) * x**2, "drops the imaginary part"),  # A branch, which is z / |z| for complex z
        (lambda x: math.sin(x), "drops the imaginary part"),  # A compiled library: float(z), with a warning
        (_real_only, "gets complex numbers, but raised TypeError"),
    ],
)
def test_black_box_complex_step_spoiled(function, message):
    """A function that spoils the complex step is caught at the first call, by central differences."""
    x = cas.MX.sym("x")
    y = black_box(function, fd_method="complex")(x)
    with pytest.raises(RuntimeError, match=message):
        cas.Function("J", [x], [cas.jacobian(y, x)])(1.5)


def _rosenbrock(x, a):
    return np.array([(a - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2, x[0] * x[1]])


def _rosenbrock_jacobian(x, a):
    J_x = np.array([[-2 * (a - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2), 200 * (x[1] - x[0] ** 2)], [x[1], x[0]]])
    return J_x, np.array([2 * (a - x[0]), 0.0])


def _rosenbrock_hessian(x, a):
    return np.array(
        [
            [[2 - 400 * x[1] + 1200 * x[0] ** 2, -400 * x[0], -2], [-400 * x[0], 200, 0], [-2, 0, 2]],
            [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
        ]
    )


@pytest.mark.parametrize(
    "options",
    [
        {"jacobian": _rosenbrock_jacobian, "hessian": _rosenbrock_hessian},
        {"fd_method": "complex", "hessian": _rosenbrock_hessian},
        {"fd_method": "complex", "jacobian": _rosenbrock_jacobian},  # The Hessian by the complex step of `jacobian`
    ],
)
def test_black_box_exact_second_derivatives(options):
    """
    With `hessian`, or the complex step of `jacobian`, second derivatives are exact, and nothing is called away from the
    point. An optimization takes the same steps as one written in AeroSandbox.
    """
    points = []

    def recorded(f):
        def g(x, a):
            points.append(np.append(np.real(x), np.real(a)))
            return f(x, a)

        return g

    options = {k: v if isinstance(v, str) else recorded(v) for k, v in options.items()}
    wrapped = black_box(recorded(_rosenbrock), n_in=[2, 1], n_out=2, **options)
    x, a, lam = cas.MX.sym("x", 2), cas.MX.sym("a"), cas.DM([1.0, 3.0])
    y = wrapped(x, a)
    xa = cas.vertcat(x, a)
    H = cas.Function("H", [x, a], [cas.hessian(cas.dot(lam, y), xa)[0]])
    H([-1.2, 1.0], 1.0)  # The first call checks
    points.clear()
    H_value = H([-1.2, 1.0], 1.0).full()
    np.testing.assert_allclose(H_value, np.tensordot(lam.full()[:, 0], _rosenbrock_hessian([-1.2, 1.0], 1.0), 1), rtol=1e-14)
    np.testing.assert_array_equal(points, [[-1.2, 1.0, 1.0]] * len(points))
    by_differences = black_box(_rosenbrock, n_in=[2, 1], n_out=2, jacobian=_rosenbrock_jacobian)(x, a)
    H_differences = cas.Function("H", [x, a], [cas.hessian(cas.dot(lam, by_differences), xa)[0]])([-1.2, 1.0], 1.0)
    np.testing.assert_allclose(H_value, H_differences, rtol=1e-6, atol=1e-6 * np.max(np.abs(H_value)))

    def solve(f):
        opti = asb.Opti()
        x = opti.variable(init_guess=np.array([-1.2, 1.0]))
        a = opti.parameter(1.0)
        y = f(x, a)
        opti.minimize(y[0])
        opti.subject_to(y[1] >= -2)
        sol = opti.solve(verbose=False)
        return sol(x), sol.iterations

    (x_box, iterations_box), (x_exact, iterations_exact) = solve(wrapped), solve(_rosenbrock)
    np.testing.assert_allclose(x_box, x_exact, atol=1e-9)
    assert iterations_box == iterations_exact


def test_black_box_hessian_errors():
    x = cas.MX.sym("x", 2)
    for hessian, message in [
        (lambda x: np.ones((2, 3)), r"shape \(1, 2, 2\), the Hessian of each output"),
        (lambda x: np.array([[1.0, 2.0], [2.0 + 1e-9, 1.0]]), "must return symmetric matrices"),
    ]:
        y = black_box(lambda x: x[0] * x[1], n_in=[2], jacobian=lambda x: x[::-1], hessian=hessian)(x)
        with pytest.raises(RuntimeError, match=message):
            cas.Function("H", [x], [cas.hessian(y, x)[0]])([1.0, 2.0])
    # With `sparsity`, second derivatives outside of it are errors, as first ones are
    for extra, message in [(0.0, None), (1.0, r"output 0 by inputs x\[0\] and x\[1\] of 1.0, but `sparsity` says")]:
        H = np.array([[[2.0, extra], [extra, 0.0]], [[0.0, 0.0], [0.0, 2.0]]])
        y = black_box(
            lambda x: x**2, n_in=[2], n_out=2, jacobian=lambda x: np.diag(2 * x), hessian=lambda x: H, sparsity=np.eye(2)
        )(x)
        hessian = cas.Function("H", [x], [cas.hessian(cas.sum1(y), x)[0]])
        if message is None:
            np.testing.assert_array_equal(hessian([1.0, 2.0]), 2 * np.eye(2))
        else:
            with pytest.raises(RuntimeError, match=message):
                hessian([1.0, 2.0])
    with pytest.raises(ValueError, match="needs first derivatives"):
        black_box(lambda x: x**2, hessian=lambda x: 2.0)
    with pytest.raises(ValueError, match="without `library`"):
        black_box(lambda x: x**2, fd_method="complex", library="torch")


def test_black_box_complex_step_where_it_cannot_be_checked():
    """
    Where central differences are not finite, the check of the complex step warns once, and checks at the next call where
    they are. A code that varies on the scale of the steps of the check passes with a smaller `fd_step`.
    """
    x = cas.MX.sym("x")
    spoiled = black_box(lambda x: np.sqrt(x) * np.abs(x), fd_method="complex")
    J = cas.Function("J", [x], [cas.jacobian(spoiled(x), x)])
    with pytest.warns(UserWarning, match="could not be checked for the inputs x, since central differences"):
        J(1e-7)  # The step of the check is 2^-17, so sqrt() is NaN at x - step
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        J(2e-7)  # No second warning
    with pytest.raises(RuntimeError, match="drops the imaginary part"):
        J(1.5)

    for fd_step in [None, 1e-9]:
        fast = black_box(lambda x: np.sin(4.1e5 * x), fd_method="complex", fd_step=fd_step)
        J = cas.Function("J", [x], [cas.jacobian(fast(x), x)])
        if fd_step is None:
            with pytest.raises(RuntimeError, match=r"varies on the scale of the steps .*give.*`fd_step=`"):
                J(0.0)
        else:
            assert float(J(0.0)) == pytest.approx(4.1e5, rel=1e-15)

    # With "nan", a constant input is not stepped, neither by the complex step nor by its check: it has no colour of its
    # own. Checked at the first call (from 0.3), and again at a later call, after a warning (from 1e-7, at a NaN)
    def h(x, a):
        return np.stack([np.sqrt(x[0]) * x[0] * a, x[1] ** 2 + a])

    for start, n_warnings in [(0.3, 0), (1e-7, 1)]:
        results = []
        for function in [h, black_box(h, n_in=[2, 1], n_out=2, fd_method="complex", sparsity="nan")]:
            opti = asb.Opti()
            x = opti.variable(init_guess=np.array([start, 0.5]), lower=0)
            with warnings.catch_warnings(record=True) as caught:  # The first check is at the trace, in the call
                warnings.simplefilter("always")
                y = function(x, 2.0)
                opti.minimize((y[0] - 3) ** 2 + (y[1] - 4) ** 2)
                results.append(opti.solve(verbose=False)(x))
            if function is not h:
                assert sum("could not be checked for the inputs x[0]," in str(w.message) for w in caught) == n_warnings
        np.testing.assert_allclose(results[1], results[0], atol=1e-8)


def test_black_box_complex_step_checked_where_it_can_tell():
    """
    Where a slope is zero, as of `abs(x) ** 2` at 0, a complex step that drops the imaginary part agrees with central
    differences: the check tells nothing there, so it runs again for that output where it has changed, and finds it. Not
    for an output that has shown a slope, nor where it keeps its value, as one that does not depend on the input; one that
    changes with another input is checked at each change, but not where `sparsity` says that it does not depend on this
    one. In an `Opti`, the error comes through as it is, also of a box with two outputs of which only the one that drops
    the imaginary part has no slope at the start.
    """

    def checks(J, point, calls) -> int:
        """The inputs that the check steps at the point: it calls the function 4 times away from it for each."""
        before = len(calls)
        J(point)
        return sum(np.isrealobj(c) and not np.array_equal(c, point) for c in calls[before:]) // 4

    x = cas.MX.sym("x")
    expected = {"drops": [0], "x ** 2": [0, 1, 0, 0], "flat": [0, 0, 0, 0]}  # Again at 0, then at 1e-7, 1.5 and 2
    for name, f in [("drops", lambda x: abs(x) ** 2), ("x ** 2", lambda x: x**2), ("flat", lambda x: 0 * x + 1)]:
        calls = []
        J = cas.Function("J", [x], [cas.jacobian(black_box(lambda x: calls.append(x) or f(x), fd_method="complex")(x), x)])
        J(0.0)  # Its first call also sets up the box, and checks
        assert [checks(J, point, calls) for point in [0.0, 1e-7, 1.5, 2.0][: len(expected[name])]] == expected[name]
        if name == "drops":
            with pytest.raises(RuntimeError, match="drops the imaginary part"):
                J(1e-7)
        else:
            assert float(J(1.5)) == (0 if name == "flat" else 3)

    for sparsity, expected in [(None, [1, 1]), (np.array([[False, True]]), [0, 0])]:  # Of y[0], at y[1] = 2 and 3
        calls = []
        y = cas.MX.sym("y", 2)
        box = black_box(lambda y: calls.append(y) or y[1] ** 2, n_in=[2], fd_method="complex", sparsity=sparsity)
        J = cas.Function("J", [y], [cas.jacobian(box(y), y)])
        J([0.0, 1.0])
        assert [checks(J, np.array([0.0, b]), calls) for b in [2.0, 3.0]] == expected
        np.testing.assert_array_equal(J([0.0, 3.0]), [[0.0, 6.0]])

    for sparsity in [None, np.ones((2, 1))]:
        opti = asb.Opti()
        x = opti.variable(init_guess=0.0)
        y = black_box(lambda x: np.array([x, abs(x) ** 2]), n_out=2, fd_method="complex", sparsity=sparsity)(x)
        opti.minimize(y[1] + 0 * y[0] + (x - 3) ** 2)
        with pytest.raises(ValueError, match="drops the imaginary part"):
            opti.solve(verbose=False)


def test_black_box_messages_name_lambdas_by_their_place():
    from aerosandbox.modeling.black_box import _name_of

    pair, line = (lambda x: x, lambda x: 2 * x), sys._getframe().f_lineno
    assert [_name_of(f) for f in pair] == [
        f"the lambda at line {line}, column {column} of test_black_box.py" for column in (19, 32)
    ]
    assert _name_of(_rosenbrock) == "`_rosenbrock`"
    cell = eval(compile("lambda x: x", "/tmp/ipykernel_12/3021438459.py", "eval"))
    assert _name_of(cell).endswith(" of a notebook cell")


def test_a_failed_solve_with_differenced_second_derivatives_says_what_to_try():
    """Second derivatives by finite differences are wrong at a kink, so a failed solve suggests `exact_hessian=False`."""
    kinked = black_box(lambda x: abs(x - 1) + x**2)
    exact = black_box(lambda x: x**2, jacobian=lambda x: 2 * x, hessian=lambda x: 2.0)
    for function, exact_hessian, says_so in [(kinked, True, True), (kinked, False, False), (exact, True, False)]:
        opti = asb.Opti()
        x = opti.variable(init_guess=3)
        opti.subject_to(function(x) <= -1)  # Infeasible: the solve fails
        with pytest.raises(asb.Opti.SolveError) as error:
            opti.solve(max_iter=20, exact_hessian=exact_hessian, verbose=False)
        assert ("exact_hessian=False" in " ".join(error.value.__notes__)) == says_so
