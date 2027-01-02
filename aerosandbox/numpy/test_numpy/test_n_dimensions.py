"""Unknowns with any number of dimensions behave as NumPy's arrays: values, shapes, and first derivatives."""

import gc
from typing import Any, Sequence

import casadi as cas
import numpy as onp
import pytest
from numpy.lib.stride_tricks import sliding_window_view

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.numpy.test_numpy.test_matches_numpy import _make_input as make_input
from aerosandbox.numpy.test_numpy.test_matches_numpy import test_matches_numpy as check
from aerosandbox.optimization._casadi_engine import adopt, from_casadi, to_casadi

T, M, V, S = (2, 3, 4), (3, 4), (4,), ()
STACK, SQ, POINTS = (2, 5, 3, 3), (3, 3), (5, 3)
MASK = onp.arange(24).reshape(T) % 3 == 0


def _set(np, x):
    x = np.array(x)
    x[:, 1, ::2] = x[:, 0, 1:3]
    x[1, [0, 2]] *= 2
    return x


def _use_methods(np, x):
    x = np.array(x).real
    x.sort(axis=1)
    x[0].copy().fill(1)  # Changes only the copy
    return x.mT.compress([True, False, True], axis=2)


def _use_zeros(np, x):
    """Steps that keep the zeros of constants as structural zeros in CasADi, and steps that need them stored"""
    v = np.stack([x, onp.zeros(T), -x, onp.ones(T)], axis=-1) / (2 + np.cos(x))[..., None]
    v[:, 0, 3] = 0
    return np.cumsum(np.sin(v) * [1, 5, 2, 3], axis=1) @ onp.array([[1.0], [0], [0], [4]])


CASES = {
    "slices": (lambda np, x: x[..., None, ::-2], T),
    "index lists": (lambda np, x: x[[1, 0], :, [2, 0]], T),
    "mask": (lambda np, x: x[MASK], T),
    "set elements": (_set, T),
    "reshape": (lambda np, x: x.reshape(-1, 4), T),
    "reshape, order=F": (lambda np, x: x.reshape(4, 6, order="F"), T),
    "transpose": (lambda np, x: np.transpose(x, (1, 2, 0)), T),
    "transpose, as a method": (lambda np, x: x.transpose(1, 2, 0) * x.transpose((1, 2, 0)) + x.transpose().sum(), T),
    "methods, such as x.mT": (_use_methods, T),
    "swapaxes": (lambda np, x: np.swapaxes(x, 0, 1), T),
    "broadcast, new axes at both ends": (
        lambda np, x, y: x[:, None, :, None] * y,
        (3, 4),
        (2, 3, 5, 4, 2),
    ),
    "broadcast, short last axis": (
        lambda np, x: x[..., None] * onp.ones(3),
        (6, 5),
    ),
    "pairs of points": (
        lambda np, x, y: x[:, None, :] - y[None, :, :],
        POINTS,
        POINTS,
    ),
    "sum, two axes": (lambda np, x: np.sum(x, axis=(0, 2)), STACK),
    "sum, short last axis": (lambda np, x: np.sum(x, axis=-1), (4, 5, 3)),
    "max, middle axis": (lambda np, x: np.max(x, axis=1, keepdims=True), T),
    "prod": (lambda np, x: np.prod(x, axis=(1, 2)), T),
    "sum of nothing": (lambda np, x: np.sum(x[:, :0], axis=1) + x[:, 0], T),
    "cumsum": (lambda np, x: np.cumsum(x, axis=1), T),
    "cumprod": (lambda np, x: np.cumprod(x, axis=0), T),
    "maximum.accumulate": (lambda np, x: np.maximum.accumulate(x, axis=1), T),
    "stack": (lambda np, x, y: np.stack([x, y], axis=1), T, T),
    "concatenate": (lambda np, x, y: np.concatenate([x, y], axis=2), T, (2, 3, 1)),
    "block": (lambda np, x, y: np.block([[x, y], [y, x]]), M, M),
    "matmul, stacks": (lambda np, a, b: a @ b, STACK, (5, 3, 2)),
    "matmul, one matrix": (lambda np, a, b: a @ b, SQ, (5, 3, 2)),
    "matmul, vector": (lambda np, a, b: a @ b, T, V),
    "solve": (
        lambda np, a, b: np.linalg.solve(a + 3 * onp.eye(3), b[..., None]),
        STACK,
        POINTS,
    ),
    "inv": (lambda np, a: np.linalg.inv(a + 3 * onp.eye(3)), STACK),
    "det": (lambda np, a: np.linalg.det(a), STACK),
    "det of a large matrix": (lambda np, a: np.linalg.det(2 * a), (12, 12)),
    "tensordot": (lambda np, a, b: np.tensordot(a, b, 2), T, M),
    "dot": (lambda np, a, b: np.dot(a, b), M, (2, 4, 3)),
    "inner": (lambda np, a, b: np.inner(a, b), T, M),
    "kron": (lambda np, a, b: np.kron(a, b), (2, 3), T),
    "sort": (lambda np, x: np.sort(x, axis=1), (2, 7, 2)),
    "quantile": (lambda np, x: np.quantile(x, [0.2, 0.9], axis=(0, 2)), T),
    "median": (lambda np, x: np.median(x, axis=1), T),
    "take_along_axis": (
        lambda np, x: np.take_along_axis(x, onp.zeros((2, 1, 4), int), axis=1),
        T,
    ),
    "sliding windows": (lambda np, x: sliding_window_view(x, 2, axis=1), T),
    "zeros of numbers among unknowns": (_use_zeros, T),
    "apply_along_axis": (lambda np, x: np.apply_along_axis(np.cumsum, 1, x), T),
    **{
        f"einsum {subscripts}": (
            lambda np, *args, subscripts=subscripts: np.einsum(subscripts, *args),
            *shapes,
        )
        for subscripts, *shapes in [
            ("ijk,jk->i", T, M),
            ("ijk->kji", T),
            ("aii->a", (2, 3, 3)),
            ("...ij,...j", STACK, POINTS),
            ("ij,jk,kl->il", M, (4, 2), (2, 3)),
            ("i,j", V, V),
        ]
    },
}


@pytest.mark.parametrize("name", CASES)
def test_n_dimensions(name):
    function, *shapes = CASES[name]
    check(onp, function, shapes)


# PyTorch has no such functions
WITHOUT_TENSORS = {"maximum.accumulate", "sliding windows"}


@pytest.mark.parametrize("name", [i for i in CASES if i not in WITHOUT_TENSORS])
def test_derivatives_by_tensors(name):
    """The solution of a problem with such a step has derivatives by a tensor in the problem."""
    torch = pytest.importorskip("torch")
    function, *shapes = CASES[name]
    numbers = [make_input(shape, seed=i) for i, shape in enumerate(shapes)]

    def compute(p):
        return np.sum(function(np, *[x / p for x in numbers]))

    p = np.asarray(torch.tensor(1.3, dtype=torch.float64, requires_grad=True))
    opti = asb.Opti()
    unknowns = [opti.variable(init_guess=x) for x in numbers]
    opti.subject_to([x * p == value for x, value in zip(unknowns, numbers)])
    sol = opti.solve(verbose=False)
    result = sol(np.sum(function(np, *unknowns)))
    assert result.item() == pytest.approx(compute(1.3))
    (gradient,) = torch.autograd.grad(result, p)
    slope = (compute(1.3 + 1e-5) - compute(1.3 - 1e-5)) / 2e-5
    assert gradient.item() == pytest.approx(slope, rel=1e-5, abs=1e-6)


def test_opti_with_n_dimensions():
    opti = asb.Opti()
    goal = onp.linspace(-2, 2, 24).reshape(T)
    lower, upper = onp.array([[-1.5], [-1], [-0.5]]), onp.full(T, 1.2)
    p = opti.parameter(value=goal)
    x = opti.variable(
        init_guess=onp.zeros(T),
        scale=onp.arange(1, 25).reshape(T),
        lower=lower,
        upper=upper,
    )
    dual = opti.subject_to(x[:, 1] <= 0.3)
    opti.minimize(np.sum((x - p) ** 2))

    def check_solution(sol, goal):
        expected = onp.clip(goal, lower, upper)
        expected[:, 1] = onp.minimum(expected[:, 1], 0.3)
        result = sol(x)
        assert result == pytest.approx(expected, abs=1e-5)
        assert result.flags.c_contiguous and result.flags.owndata
        slopes = onp.where(expected[:, 1] == 0.3, 2 * (goal[:, 1] - 0.3), 0)
        assert sol(dual) == pytest.approx(slopes, abs=1e-4)

    check_solution(opti.solve(verbose=False), goal)
    opti.set_value(p, goal[::-1])
    check_solution(opti.solve(verbose=False), goal[::-1])


@pytest.mark.parametrize("ord", [None, 1, 2, 3, onp.inf])
def test_derivative_of_a_norm_of_zero(ord):
    x = cas.MX.sym("x", 6)
    y = to_casadi(np.linalg.norm(from_casadi(x, onp.zeros((2, 3))), ord, axis=1))
    slopes = cas.Function("f", [x], [cas.jacobian(y, x), cas.hessian(y[0], x)[0]])
    for slope in slopes([0, 0, 0, 0, 0, 2]):
        assert not onp.isnan(slope.full()).any()
    assert slopes([0, 0, 0, 0, 0, 2])[0].full() == pytest.approx(onp.eye(6)[[1, 5]] * [[0], [1]])  # fmt: skip


LARGE = onp.random.default_rng(0).normal(size=(40, 300))
MATRIX, VECTOR = onp.random.default_rng(0).normal(size=(8, 25)), onp.random.default_rng(1).normal(size=200)


@pytest.mark.parametrize(
    "shape, product",
    [
        ((3, 8), lambda x: x @ MATRIX),
        ((8,), lambda x: x @ MATRIX),
        ((2, 3, 8), lambda x: x @ MATRIX),
        ((200,), lambda x: x @ VECTOR),
        ((25,), lambda x: MATRIX @ x),
        ((25, 3), lambda x: MATRIX @ x),
        ((200,), lambda x: VECTOR @ x),
        ((3, 8), lambda x: np.sin(x @ MATRIX) @ MATRIX.T),
    ],
)
def test_products_with_large_matrices_of_numbers(shape, product, monkeypatch):
    """
    In an `Opti`, where the derivatives of the unknown factor are neither constant nor sparse, they are computed by NumPy,
    with the values of NumPy's product and the first and second derivatives of CasADi's own.
    """
    from aerosandbox.optimization import _casadi_engine

    monkeypatch.setattr(_casadi_engine, "PYTHON_CALL", 100)  # "Large" from here on: CasADi takes minutes for real ones
    value = make_input(shape, seed=0)
    weights = cas.DM(onp.linspace(-1, 1, onp.size(product(value))))
    result = product(_dense(asb.Opti().variable(init_guess=value, scale=1)))  # Keeps its products alive
    y = to_casadi(result, flat=True)
    [x] = cas.symvar(y)
    f = cas.Function("f", [x], [y, cas.jacobian(y, x), cas.hessian(cas.dot(weights, y), x)[0]])
    assert _uses_numpy(f)
    [plain] = _casadi_engine._without_products([y])  # As for `jit=True`, which CasADi can expand, too
    x_sx = cas.SX.sym("x", x.numel())
    y_sx = cas.Function("y", [x], [plain]).expand()(x_sx)
    reference = cas.Function("f", [x_sx], [cas.jacobian(y_sx, x_sx), cas.hessian(cas.dot(weights, y_sx), x_sx)[0]])
    y_value, *derivatives = (onp.array(r) for r in f(value.ravel()))
    assert y_value.ravel() == pytest.approx(onp.ravel(product(_dense(value))), rel=1e-12)
    for a, b in zip(derivatives, reference(value.ravel())):
        assert a == pytest.approx(onp.array(b), rel=1e-12, abs=1e-12)


def _uses_numpy(f: cas.Function) -> bool:
    return any(g.name().startswith("product") for g in f.find_functions())


def _dense(x):
    """An array whose derivatives by x are not constant and, by its steps, can be dense (those by two elements of x are)."""
    return np.sin(x + np.sum(x[..., :2]) / 10)


def test_casadi_keeps_its_own_products_where_derivatives_are_constant():
    """
    CasADi computes the derivatives of its own products by constant ones, of an affine factor, once, as constants, and by
    sparse ones, such as those of `np.sin(x)`, in a time of their entries. It keeps them where the matrix has zeros, which
    leave out what they multiply, and outside of an `Opti`, so that users can save such graphs and expand them to SX.
    """
    with_zero = LARGE.copy()
    with_zero[0, 0] = 0
    x = asb.Opti().variable(init_guess=onp.ones((3, 40)))
    for y, by_numpy in [
        (x @ LARGE, False),
        ((2 * x[::-1] - 1) @ LARGE + np.sum(x), False),
        (np.sin(x) @ LARGE, False),
        (np.sin(x @ LARGE) @ LARGE.T, True),
        (np.concatenate([x[:1], _dense(x[1:])]) @ LARGE, True),
        (_dense(x) @ with_zero, False),
        (_dense(from_casadi(cas.MX.sym("x", 120), onp.ones((3, 40)))) @ LARGE, False),
    ]:
        y = to_casadi(y)
        assert _uses_numpy(cas.Function("f", cas.symvar(y), [y])) == by_numpy


def test_products_live_as_long_as_their_problem():
    """Rebuilt problems leave no products behind. A solution outlives its `Opti`, and `opti.casadi()` gives CasADi's own."""
    from aerosandbox.optimization import _casadi_engine

    def solve(i):
        opti = asb.Opti()
        x = opti.variable(init_guess=onp.zeros(40), scale=1)
        y = np.sum(np.tanh(_dense(x) @ (LARGE * (1 + i / 10)) - 1) ** 2)
        opti.minimize(y + np.sum(x**2))
        exported = opti.casadi(y)
        return opti.solve(verbose=False), x, y, cas.Function("y", cas.symvar(exported), [exported])

    live = []
    for i in range(4):
        solve(i)
        gc.collect()
        live.append(len(_casadi_engine._products))
    assert live[1:] == live[:1] * 3
    sol, x, y, function = solve(4)
    gc.collect()
    assert len(_casadi_engine._products) > live[0]
    assert sol(y) == pytest.approx(float(function(sol(x))), rel=1e-12)
    assert not _uses_numpy(function)


def test_zeros_of_a_constant_leave_out_what_they_multiply():
    """As CasADi does with a single zero, and as `np.array([0, y, z])` did in 4.x: fewer nonzeros for the solver."""
    x = cas.MX.sym("x", 6)
    v = from_casadi(x, onp.zeros((2, 3)))
    for y in (v * onp.array([0, 1, 1]), onp.array([[0, 1, 0], [0, 0, 2]]) @ v.T):
        assert cas.jacobian(to_casadi(y), x).nnz() == 4


def test_zeros_among_unknowns_stay_out_of_the_derivatives():
    """
    The zeros of `np.array([a, 0, 0])` are followed through the steps that CasADi computes exactly there: a result that is
    all zeros is the constant zero, as a single zero is, and sums leave such parts out. So in symmetric flight, a fuselage
    has no side force in the graph.
    """
    x = cas.MX.sym("x", 2)
    a, b = from_casadi(x, onp.ones(2))
    v, w = np.array([a, 0, 0]), np.array([a, 1.0, 0])
    w[1] = b
    w[0] = 0
    y = np.cross(v, w) * b + np.sum(v * w) + v / b + onp.eye(3) @ v
    assert to_casadi(np.sum(v * w)).is_zero() and to_casadi(np.cross(v, w)[:2]).is_zero()
    assert cas.jacobian(to_casadi(np.sum(y * w)), x).nnz() == 0  # [a / b + a, 0, a b^2] * [0, b, 0]
    flow = np.array([a, 0, b]) + np.cross(np.stack([v, w]) - onp.array([0.5, 0, 0]), onp.zeros(3))  # Without rotation
    assert to_casadi(flow[:, 1]).is_zero()
    e = from_casadi(cas.vertcat(x[0], cas.MX(1, 1), x[1]), onp.ones(3))  # A user's expression with a structural zero
    assert cas.Function("e", [x], [to_casadi(np.cumsum(e))])([2, 3]).full().ravel().tolist() == [2, 2, 5]
    # By CasADi's own rules, with the values of constants: a branch whose condition is known to be false drops out, but
    # arctan2 stores all its elements, also arctan2(0, 0)
    assert to_casadi(np.where(0.0 * a > 1, b, 0.0)).is_zero()
    assert not to_casadi(np.arctan2(v, w)[2]).is_constant() and to_casadi((v * w)[2]).is_zero()

    opti = asb.Opti()
    nose, alpha = opti.variable(init_guess=-0.5), opti.variable(init_guess=3.0)
    xsecs = [asb.FuselageXSec(np.array([x, 0, 0]), radius=r) for x, r in [(nose, 0), (nose + 0.3, 0.08), (1.8, 0)]]
    fuselage = asb.Fuselage(xsecs=xsecs)
    aero = asb.AeroBuildup(
        asb.Airplane(fuselages=[fuselage]), asb.OperatingPoint(velocity=20, alpha_deg=alpha)
    )._fuselage_aerodynamics(fuselage)
    assert to_casadi(aero.F_g[1]).is_zero() and not to_casadi(aero.F_g[2]).is_constant()
    # Without rotation, its forces do not depend on the reference point, also at an airspeed of the optimizer: the rates
    # per unit of distance flown, zero over the airspeed, are known zeros.
    speed, x_ref = opti.variable(init_guess=20.0), opti.variable(init_guess=0.5)
    aero = asb.AeroBuildup(
        asb.Airplane(fuselages=[fuselage]), asb.OperatingPoint(velocity=speed, alpha_deg=alpha), xyz_ref=np.array([x_ref, 0, 0])
    )._fuselage_aerodynamics(fuselage)
    assert to_casadi(aero.F_g[1]).is_zero() and not cas.depends_on(to_casadi(aero.F_g), cas.symvar(to_casadi(x_ref))[0])


def test_known_zeros_over_unknowns():
    """
    A known zero over an array whose value is NaN is zero: that value is unknown (a symbol of CasADi) or holds only at the
    initial guess. Over a known zero, it is NaN.
    """
    s = cas.MX.sym("s", 2)
    v = adopt(s)
    zero = np.where(v > 0, 0.0, 0.0)
    f = cas.Function("f", [s], [to_casadi(zero / (v + 1), flat=True), to_casadi(zero / zero, flat=True)])
    over_v, over_zero = (onp.ravel(r.full()) for r in f([1, 2]))
    assert over_v.tolist() == [0, 0] and onp.isnan(over_zero).all()
    assert to_casadi((onp.array([0.0, 2.0]) / from_casadi(s, onp.ones(2)))[0]).is_zero()  # Also the zeros of numbers

    opti = asb.Opti()
    x = opti.variable(init_guess=-1.0, lower=1)
    opti.minimize((x - 2) ** 2)
    assert opti.solve(verbose=False)(np.where(x > 0, 0.0, 0.0) / np.sqrt(x)) == 0


SPECIAL = onp.array([0, -0.0, 1, -1, onp.inf, -onp.inf, onp.nan])
STEPS = "add subtract negative positive multiply divide maximum minimum fmax fmin less greater absolute fabs sqrt square "
STEPS += "power float_power hypot arctan2 sin tan sinh tanh arcsin arctan arcsinh arctanh floor ceil sign deg2rad radians "
STEPS += "rad2deg degrees exp log cos fmod less_equal"


@pytest.mark.parametrize("name", [*STEPS.split(), "where"])
def test_zeros_among_unknowns_give_the_numbers_of_numpy(name):
    """Also 0 * inf, 0 / 0, log(0): NaN, -inf, where CasADi's structural zeros would give zero."""
    x = cas.MX.sym("x", 2)
    a, b = from_casadi(x, onp.array([2.0, -3.0]))
    arrays = [np.array([a, 0, b, 0, 0, 1, 0]), np.array([b, 0, 0, a, 0, 0, 1])]
    zeros, special = arrays[0][[1, 3, 4]], SPECIAL[[0, 4, 6]]  # Known to be zero; 0, inf, NaN
    cases: list[Sequence[Any]]
    if name == "where":
        cases = [(SPECIAL > 0, arrays[0], SPECIAL), (arrays[1] > 0, arrays[0], b), (special > 0, zeros, special),
                 (arrays[1] > 0, arrays[0], 0.0), (arrays[1] > 0, 0.0, arrays[0])]  # fmt: skip
    elif getattr(onp, name).nin == 1:
        cases = [arrays[:1], [zeros]]
    else:
        cases = [(arrays[0], SPECIAL), (SPECIAL, arrays[0]), (arrays[0], a), (b, arrays[0]), arrays]
        cases += [(zeros, special), (special, zeros), (zeros, arrays[1][[1, 3, 4]]), (zeros, arrays[1][[1, 2, 4]])]
        cases += [(np.log(arrays[0]), arrays[1]), (zeros, np.log(arrays[0][[1, 3, 4]])), (zeros, b)]
        if name not in ("divide", "fmod"):  # A quotient with a single zero follows CasADi's rule (see the engine)
            cases += [(arrays[0], 0.0), (0.0, arrays[0]), (zeros, 0.0)]
    for args in cases:
        with onp.errstate(all="ignore"):
            result = getattr(np, name)(*args)
            expected = getattr(onp, name)(*[np.get_value(i) if np.is_symbolic(i) else i for i in args])
        y, total = cas.Function("y", [x], [to_casadi(result, flat=True), to_casadi(np.sum(result))])([2, -3])
        # Exact where it matters (zeros, inf, NaN); elsewhere CasADi's math library may differ from NumPy's in the last bit
        rtol = 4 * onp.finfo(float).eps
        onp.testing.assert_allclose(onp.ravel(y), expected, rtol=rtol, atol=0)
        onp.testing.assert_allclose(float(total), onp.sum(expected), rtol=rtol, atol=0)  # (A sum leaves out known zeros.)


def test_distances_of_all_pairs():
    """Three drones swap places. The distance of each one to itself is zero, where a square root has no slope."""
    start = onp.array([[0, 0, 0], [10, 0, 0], [5, 8, 0]])
    goal = onp.array([[10, 0, 0], [0, 0, 0], [5, -8, 0]])
    opti = asb.Opti()
    guess = onp.linspace(start, goal, 20, axis=1)
    guess[:2, :, 2] += [[0.1], [-0.1]]
    x = opti.variable(init_guess=guess)  # (drone, time, xyz)
    gap = np.linalg.norm(x[:, None] - x[None, :], axis=-1)
    opti.subject_to([x[:, 0] == start, x[:, -1] == goal])
    opti.subject_to([gap[i, j] >= 2 for i in range(3) for j in range(i + 1, 3)])
    opti.minimize(np.sum(np.diff(x, axis=1) ** 2))
    gap = opti.solve(verbose=False)(gap)
    assert onp.min(gap[onp.triu_indices(3, 1)]) == pytest.approx(2, abs=1e-6)
    assert gap[range(3), range(3)] == pytest.approx(0)


def test_messages_name_elements_by_their_index():
    opti = asb.Opti()
    x = opti.variable(init_guess=onp.where(onp.arange(24) == 18, 0, 1).reshape(T))
    opti.subject_to(x[1] >= -5)
    opti.minimize(np.sum(np.log(x)))
    assert opti.x.shape == (24,)
    assert "(index [1, 1, 2] of 24)" in opti._find_variable_declaration(
        18, return_string=True
    )
    assert "(index [1, 2] of 12)" in opti._find_constraint_declaration(
        6, return_string=True
    )
    [message] = [p["message"] for p in opti.check()["problems"]]
    assert "`x` (element [1, 1, 2] of 24, " in message


def test_errors_say_what_to_write():
    x = asb.Opti().variable(init_guess=onp.ones(T))
    with pytest.raises(TypeError, match=r"known only after `opti.solve\(\)`.*np.max"):
        np.argmax(x, axis=1)
    with pytest.raises(TypeError, match=r"use `sol\(x\)`"):
        f"{x[0, 0, 0]:.2f}"
    with pytest.raises(TypeError, match="np.where"):
        x[x > 0]
    with pytest.raises(ValueError, match=r"np.concatenate\(\[\[s\], x\]\)"):
        np.concatenate((x[0, 0, 0], x[0, 0]))
    with pytest.raises(TypeError, match=r"x = np.where\(x > 1, 0, x\)"):
        x[x > 0] = 0

    # Python's chained comparison needs `bool(0 <= y)`
    opti = asb.Opti()
    y = opti.variable(init_guess=0.5)
    with pytest.raises(TypeError, match=r"write `opti.bounded\(0, x, 1\)`, or give the variable `lower=` and `upper=`"):
        opti.subject_to(0 <= y <= 1)
    with pytest.raises(TypeError, match=r"(?m)use `sol\(x\)`\.$"):  # Without that advice, if no comparison
        bool(y + 1)


def test_whole_axes_need_no_lists_of_numbers():
    """Lists would need as much memory as the arrays, again in each derivative."""
    x = asb.Opti().variable(init_guess=onp.ones((40, 40)))
    y = np.sum(np.moveaxis(x[:, None, :] * onp.ones((30, 1)), -1, 0), axis=1)
    f = cas.Function("f", cas.symvar(y.__MX__()), [y.__MX__()])
    steps = f.str(True).split("Algorithm:")[1]
    assert "repmat" in steps and "repsum" in steps
    assert "[" not in steps.replace("input[0][0]", "").replace("output[0][0]", "")


@pytest.mark.parametrize("shape, axis", [((8, 101), 0), ((3, 8, 101), 1)])
def test_derivatives_of_sums_over_an_axis_keep_their_zeros(shape, axis):
    """
    In forward mode, the derivatives by each variable of a sum over the variables' axis, as of the coordinates of an airfoil
    over its Kulfan weights, need only that variable's part of the array: no step stores the whole array again.
    """
    x = asb.Opti().variable(init_guess=onp.ones(shape[:-1]))
    y = to_casadi(np.sum(x[..., None] * make_input(shape, seed=0), axis=axis), flat=True)
    (variables,) = cas.symvar(y)
    jacobian = cas.jacobian(y, variables, {"helper_options": {"ad_weight": 0}})  # Forward mode
    f = cas.Function("f", [variables], [jacobian])
    steps = [f.instruction_MX(i) for i in range(f.n_instructions()) if f.instruction_id(i) == cas.OP_PROJECT]
    assert max((step.nnz() for step in steps), default=0) < onp.prod(shape) / 2
