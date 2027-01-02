"""Tests of the factor of the solid cores as one block in optimizations, against CasADi's derivatives of its formula."""

from types import SimpleNamespace

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D.singularities import (
    uniform_strength_horseshoe_singularities as module,
)
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    _get_solid_core_factor,
)
from aerosandbox.optimization import _block

EDGE = 1 / 750  # Where `_smooth_step()` reaches the value of an end
# Inside the core, on both sides of the edges of `_smooth_step()`, outside, beyond, and on the axis
Q = onp.array(
    [0.5, 0.2, 0.93, 0.03, EDGE * 1.001, EDGE * 0.999, 1 - EDGE * 1.001, 1 - EDGE * 0.999, 1.0, 3.0, 0.0]
)


def differentiate(get_factors, x_value):
    """Return the factors, their Jacobian, the Hessian of a weighted sum, and its derivative along a direction."""
    opti = cas.Opti()  # Its variables are those of an optimization
    x = opti.variable(len(x_value))
    factors = cas.veccat(get_factors(x))
    rng = onp.random.default_rng(0)
    hessian, _ = cas.hessian(cas.dot(rng.normal(size=factors.numel()), factors), x)
    third = cas.jacobian(hessian @ rng.normal(size=len(x_value)), x)
    expressions = [factors, cas.jacobian(factors, x), hessian, third]
    function = cas.Function("f", [x], [cas.densify(e) for e in expressions])
    return [onp.array(y) for y in function(x_value)], function


def one_radius(x):
    n = len(Q)
    return _get_solid_core_factor(x[:n], x[n:])


def several_radii(x):
    """Unknowns and numbers, a radius per entry and one for all, and an infinite one, which is no core."""
    n = len(Q)
    return _get_solid_core_factor(x[:n], (x[n : 2 * n], x[2 * n], onp.linspace(0.5, 2, n), onp.inf))


def pairs(x):
    """Distances for each pair of a point and a vortex, and the radii of each point, as in a vortex method."""
    n = len(Q)
    distance_squared = cas.reshape(x[:n] * x[n], 1, n)  # [point, vortex]
    radii = cas.vertcat(x[n + 1], x[n + 2])  # One for each point
    factors = _get_solid_core_factor(
        np.adopt(cas.repmat(distance_squared, 2, 1)), (np.adopt(radii)[:, None], 0.7)
    )
    return cas.vec(cas.MX(factors))


def slopes(x):
    """The changes of the factors along a direction, as a stability derivative contains them."""
    return cas.jtimes(cas.veccat(one_radius(x)), x, cas.DM(onp.linspace(1, 2, x.numel())))


def grid(x):
    """
    Two groups on a grid of 2 points and n vortices, as the solid core and the sheet core of a vortex method: inputs of
    each pair, of each vortex, of each point, and numbers. The first group's radii cross; in the second, the distance
    behind a start and a weight.
    """
    n = len(Q)

    def row(v):
        return np.reshape(np.adopt(v), (1, -1))

    def column(v):
        return np.reshape(np.adopt(v), (-1, 1))

    distance_squared = row(x[:n]) * onp.array([[1.0], [0.8]])
    scales, scales_of_points = row(x[n : 2 * n]), column(x[2 * n : 2 * n + 2])
    along, starts = column(x[2 * n + 2 : 2 * n + 4]), onp.linspace(0.1, 1.4, n)[None, :]
    weight = row(x[:n]) * onp.array([[1.0], [0.5]])
    groups = (((0, 1, None), (0, 2, None)), ((3, 4, 5), (6, 7, 8)))
    inputs = [distance_squared, scales, scales_of_points, along, -row(x[2 * n + 4 :]), starts, weight, -1.0, 1.0]
    return cas.vec(cas.MX(module._get_cores_of_unknowns(groups, inputs)))


def geometries(x):
    """
    The cores of a vortex method from the coordinates, on a grid of 3 points and 4 horseshoes, as the kernel takes them
    for unknowns: the solid core of the trailing legs, with a sheet core, and of the bound legs, with a direction that
    moves too (and one of numbers), and a weight of numbers.
    """

    def row(v):
        return np.reshape(np.adopt(v), (1, -1))

    def column(v):
        return np.reshape(np.adopt(v), (-1, 1))

    field = [column(x[3 * i : 3 * i + 3]) for i in range(3)]
    left = [row(x[9 + 4 * i : 13 + 4 * i]) for i in range(3)]
    right = [left[0] + 0.1, left[1] + 0.5, left[2]]
    direction = [np.adopt(x[21 + i]) for i in range(3)]
    scales, bound_scales = [column(x[24:27]), 30.0], [column(x[27:30]), 40.0]
    start = [left[0] + 0.3, left[1], left[2]]
    weight = onp.array([[0.0, 0.6, 0.7, 1.0]] * 3) * onp.array([[1.0], [0.9], [0.0]])
    sheet = [row(x[30:34]), -1 / row(x[34:38]), weight, -1.0, 1.0]
    solid, k = ((0, 2, None), (0, 3, None)), 4
    groups = (solid, ((0, k, None), (1, k + 1, k + 4), (k + 2, k + 3, k + 4)))
    factors = [
        module._get_cores_of_unknowns(groups, [*field, *left, *direction, *start, *scales, *sheet], "sheet"),
        module._get_cores_of_unknowns(module._of_radii(2), [*field, *right, *direction, *scales], "trailing"),
        module._get_cores_of_unknowns(module._of_radii(2), [*field, *left, *right, *bound_scales], "bound"),
        module._get_cores_of_unknowns(module._of_radii(2), [*field, *left, 1.0, 0.03, 0.02, *scales], "trailing"),
    ]
    return cas.vertcat(*(cas.vec(cas.MX(f)) for f in factors))


def grid_slopes(x):
    """The same along a direction, whose derivatives are those of the block at all points."""
    return cas.jtimes(grid(x), x, cas.DM(onp.linspace(1, 2, x.numel())))


def use_formula(monkeypatch):
    """Make the factor a formula in optimizations, too, as it was."""
    monkeypatch.setattr(
        module,
        "_get_cores_of_unknowns",
        lambda groups, inputs, geometry=None: module._SolidCore(groups, geometry).formula(*map(np.adopt, inputs)),
    )


CASES = {
    one_radius: onp.concatenate([Q * 0.3**2, onp.full(len(Q), 0.3)]),
    several_radii: onp.concatenate([Q * 0.3**2, onp.full(len(Q), 0.3), [0.4]]),
    pairs: onp.concatenate([Q, [0.09, 0.3, 0.6]]),
    slopes: onp.concatenate([Q * 0.3**2, onp.full(len(Q), 0.3)]),
    grid: onp.concatenate([Q, onp.ones(len(Q)), [0.7, 1.3], [0.2, 0.5], onp.ones(len(Q))]),
    grid_slopes: onp.concatenate([Q, onp.ones(len(Q)), [0.7, 1.3], [0.2, 0.5], onp.ones(len(Q))]),
    # Points (x, y, z: 1.2, 0.52, 0.05; 2.5, 1.03, -0.02; 0.1, 0.75, 0.01) near the legs of vertices at y = 0, 0.5, 1,
    # 1.5 (x 0, 0.05, 0.1, 0; z 0, 0, 0.02, 0), a direction, radii of 0.15 and 0.18 (scales), starts and lengths
    geometries: onp.concatenate(
        [[1.2, 2.5, 0.1, 0.52, 1.03, 0.75, 0.05, -0.02, 0.01], [0, 0.05, 0.1, 0, 0, 0.5, 1.0, 1.5, 0, 0, 0.02, 0],
         [1.0, 0.03, 0.02], [1 / 0.15**2] * 3, [1 / 0.18**2] * 3, [1 / 0.2**2] * 4, [1.0, 2.0, 0.8, 1.5]]
    ),  # fmt: skip
}


@pytest.fixture
def no_runs():
    """No results of runs before and after, so that a test that fails leaves none to the tests after it."""
    _block.forget_runs()
    yield
    _block.forget_runs()


@pytest.mark.parametrize("get_factors", CASES, ids=lambda f: f.__name__)
def test_block_equals_formula(monkeypatch, get_factors):
    """Values, first, second and third derivatives, to rounding, at points inside, at the edges, and outside."""
    results, function = differentiate(get_factors, CASES[get_factors])
    use_formula(monkeypatch)
    expected_results, graph = differentiate(get_factors, CASES[get_factors])
    assert _block.has_callbacks(function(cas.MX.sym("x", function.size1_in(0)))[0])
    assert not _block.has_callbacks(graph(cas.MX.sym("x", graph.size1_in(0)))[0])
    for result, expected in zip(results, expected_results):
        assert onp.all(onp.isfinite(result))
        scale = onp.abs(expected).max()
        onp.testing.assert_allclose(result / scale, expected / scale, rtol=0, atol=1e-13)
    assert onp.count_nonzero(results[1]) > 0 and onp.count_nonzero(results[3]) > 0


@pytest.mark.usefixtures("no_runs")
@pytest.mark.parametrize("get_factors", [several_radii, pairs, grid, geometries], ids=lambda f: f.__name__)
def test_rows_only(monkeypatch, get_factors):
    """The block takes the derivatives at the rows of `_get_jets()` only: the same as with them at all points."""
    results, _ = differentiate(get_factors, CASES[get_factors])
    run, run_on_grid, tensors = module._SolidCore.run, module._SolidCore.run_on_grid, module._SolidCore.tensors

    def at_points(D, rows, n):
        result = onp.zeros((n, *D.shape[1:]))
        result[rows] = D
        return result

    def dense_run(self, X, n, active):
        (Y, D1, rows), sweep = run(self, X, n, active)

        def hessian(g):
            return at_points(sweep.hessian(g[rows]), rows, n)

        return (Y, at_points(D1, rows, n)), SimpleNamespace(nbytes=0, hessian=hessian)

    def dense_run_on_grid(self, inputs, shape, active):
        (Y, D1, rows), sweep = run_on_grid(self, inputs, shape, active)
        n = len(Y)

        def hessian(g):
            return at_points(sweep.hessian(g[rows]), rows, n)

        return (Y, at_points(D1, rows, n)), SimpleNamespace(nbytes=0, hessian=hessian)

    def dense_tensors(self, X, n, active):
        Y, *derivatives, rows = tensors(self, X, n, active)
        return Y, *(at_points(D, rows, n) for D in derivatives)

    monkeypatch.setattr(module._SolidCore, "sparse", False)
    monkeypatch.setattr(module._SolidCore, "run", dense_run)
    monkeypatch.setattr(module._SolidCore, "run_on_grid", dense_run_on_grid)
    monkeypatch.setattr(module._SolidCore, "tensors", dense_tensors)
    _block.forget_runs()
    for result, expected in zip(results, differentiate(get_factors, CASES[get_factors])[0]):
        onp.testing.assert_array_equal(result, expected)


def test_no_point_in_a_core(monkeypatch):
    """With no point inside a core, the derivatives, of the slopes too, are those of the formula: exactly 0."""
    x = onp.concatenate([onp.resize([0.0, 3.0, 1.0, 1 - EDGE * 0.999], len(Q)) * 0.3**2, onp.full(len(Q), 0.3)])
    results, _ = differentiate(slopes, x)
    use_formula(monkeypatch)
    for result, expected in zip(results, differentiate(slopes, x)[0]):
        onp.testing.assert_array_equal(result, expected)
    assert not onp.any(results[1])


def test_sparse_has_no_jets(monkeypatch):
    """The jets of a model are at all points, so a sparse one may have none."""
    monkeypatch.setattr(module._SolidCore, "jets", lambda *args: None, raising=False)
    with pytest.raises(TypeError, match="sparse"):
        _block._Block("f", False, 0, 3, module._SolidCore(module._of_radii(1)), (0,))


def test_tail_in_the_cores(monkeypatch):
    """A tail whose control points lie in the cores of the wing's trailing legs: the optimum of the formula."""

    def solve():
        opti = asb.Opti()
        twist = opti.variable(init_guess=onp.zeros(3), lower=-10, upper=10)
        airfoil = asb.Airfoil("naca0012")
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=[0, y, 0], chord=1, twist_deg=twist[i], airfoil=airfoil)
                for i, y in enumerate([0, 2])
            ],
        )
        # At the height of the wing, so that the wing's trailing legs pass the tail's control points
        tail = asb.Wing(
            symmetric=True,
            xsecs=[asb.WingXSec(xyz_le=[3, y, 0], chord=0.4, twist_deg=twist[2], airfoil=airfoil) for y in (0, 1.2)],
        )
        airplane = asb.Airplane(wings=[wing, tail], xyz_ref=[0.4, 0, 0], s_ref=4, c_ref=1, b_ref=4)
        aero = asb.VortexLatticeMethod(
            airplane, asb.OperatingPoint(velocity=30), spanwise_resolution=4, chordwise_resolution=2
        ).run()
        opti.subject_to([aero["CL"] == 0.4, aero["Cm"] == 0])
        opti.minimize(aero["CD"])
        return opti.solve(verbose=False, max_runtime=60)(twist)

    get_jets, n_in_cores = module._get_jets, []

    def count(inputs, shape, groups, active, order):
        results = get_jets(inputs, shape, groups, active, order)
        n_in_cores.append(len(results[2]))
        return results

    monkeypatch.setattr(module, "_get_jets", count)
    with_block = solve()
    assert max(n_in_cores) > 0
    use_formula(monkeypatch)
    assert solve() == pytest.approx(with_block, abs=1e-8)


@pytest.mark.usefixtures("no_runs")
def test_runs_of_one_point(monkeypatch):
    """
    A model without `values_alone` runs with slopes for values, too, once for the values, the Jacobian and the Hessian at a
    point. Without sweeps kept, as in a solve with L-BFGS, a Hessian runs again. A solve keeps the inputs of two points,
    twice as many as its calls of blocks, the least recently used going first, and the sweeps of the newest point only.
    """
    actives, run = [], module._SolidCore.run

    def counted(self, X, n, active):
        actives.append(active)
        return run(self, X, n, active)

    monkeypatch.setattr(module._SolidCore, "run", counted)
    opti = cas.Opti()
    x = opti.variable(2)
    q = onp.linspace(0, 2, 50)  # [point]: some of them inside a core of radius 1
    factors = cas.MX(_get_solid_core_factor(np.adopt(x[0] * q), np.adopt(x[1])))
    values, jacobian, hessian = (
        cas.Function("f", [x], [cas.densify(e)])
        for e in (factors, cas.jacobian(factors, x), cas.hessian(cas.sum1(factors), x)[0])
    )
    runs = _block.newest_runs
    for function in (values, jacobian, hessian, jacobian):
        function([0.2, 1.0])
    assert len(actives) == 1 and actives[0]
    expected = hessian([0.3, 1.0])
    assert len(actives) == 2 and len(runs.inputs) == 2

    _block.forget_runs()
    monkeypatch.setattr(runs, "exact_hessian", False)
    jacobian([0.3, 1.0])
    assert [results["run"][1] for results in runs.inputs.values()] == [None]
    onp.testing.assert_array_equal(hessian([0.3, 1.0]), expected)
    assert len(actives) == 4

    assert _block.count_calls(cas.vertcat(factors, 2 * factors, cas.sin(factors))) == 1
    monkeypatch.setattr(runs, "calls", 2)
    model = module._SolidCore(module._of_radii(1))
    for X in (b"a", b"b", b"a", b"c", b"d"):
        runs.at(X, 1, model, (0,)).setdefault("run", ((X,), "sweep"))
    assert {key[0]: results["run"][1] for key, results in (runs.before | runs.inputs).items()} == {
        b"b": None,
        b"a": None,
        b"c": "sweep",
        b"d": "sweep",
    }
    assert runs.at(b"b", 1, model, (0,))["run"] == ((b"b",), None)  # Back at the point before, without a run again
    runs.at(b"e", 1, model, (0,))
    assert [key[0] for key in runs.before] == [b"c", b"d"] and [key[0] for key in runs.inputs] == [b"b", b"e"]

    # Value calls run with slopes while a Jacobian follows them at their point
    _block.forget_runs()
    monkeypatch.setattr(runs, "calls", 1)
    for X, call in ((b"a", "values"), (b"a", "derivatives"), (b"b", "values"), (b"c", "values"), (b"c", "derivatives")):
        runs.at(X, 1, model, (0,), call)
        assert runs.eager == (X != b"c" or call == "derivatives")  # b's values, without a Jacobian, went at c


def test_grid_patterns():
    """
    A block on a grid depends on the entries that each point takes, at that point only, for inputs of all four shapes (an
    inactive one takes none), with the outputs as CasADi stores them. Its patterns come from the grid's structure, without
    Python's memory for the pairs of points and entries (listing them took 25 s of a lattice's 34 s set-up).
    """
    import tracemalloc

    active = (0, 1, 2, 3)

    def patterns(grid):
        shapes = (grid, (grid[0], 1), (1, grid[1]), (1, 1), (grid[0], 1))
        model = _block._Grid(SimpleNamespace(name="m", n_inputs=5, n_outputs=2), grid, shapes, hash((grid, shapes)))
        values, gradient = (_block._GridBlock("m", g, 0, grid[0] * grid[1], model, active) for g in (False, True))
        return model, [values.get_jac_sparsity(0, 0, False), *(gradient.get_jac_sparsity(0, i, False) for i in range(3))]

    model, found = patterns((3, 4))
    takes = onp.zeros((12, model.size))  # [point, entry]
    onp.put_along_axis(takes, model.indices(onp.arange(12), active), 1.0, axis=1)
    expected = [onp.tile(takes, (2, 1)), takes.T @ takes, onp.zeros((model.size, 24)), onp.tile(takes.T, (1, 2))]
    for pattern, dense in zip(found, expected):
        onp.testing.assert_array_equal(cas.DM(pattern, 1).full(), (dense != 0).astype(float))

    tracemalloc.start()
    _, found = patterns((100, 101))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert found[1].nnz() > 2 * 100 * 101 and peak < 64 * 1024  # (A list of the pairs took 2 MB)


def test_counts_from_one_function():
    """A solve makes one function of its problem for both counts of `_block`, with the objective as one more output."""
    x = cas.Opti().variable(2)
    factors = cas.MX(_get_solid_core_factor(np.adopt(x[0] * onp.linspace(0, 2, 5)), np.adopt(x[1])))
    columns = [2 * factors, cas.jacobian(factors, x)[:, 0]]
    steps = _block.function_of([*columns, cas.sum1(factors)])
    assert _block.count_calls(steps) == _block.count_calls(cas.veccat(*columns, cas.sum1(factors))) >= 2
    assert _block.contain_derivatives(columns, steps) == _block.contain_derivatives(columns) == [False, True]
    assert _block.contain_derivatives([], steps) == [] and _block.count_calls(None) == 0
    # Marks end where their steps end: the rows after a derivative, and those before it
    later = [cas.jacobian(factors, x)[:, 0], 2 * factors, 3 * x, cas.sin(cas.jacobian(factors, x)[:, 1])]
    assert _block.contain_derivatives(later) == [True, False, False, True]


def test_is_in_optimization():
    """Only inputs with symbols of an `Opti` become blocks: not numbers, nor the user's own graphs."""
    assert _block.is_in_optimization([cas.Opti().variable() * 2, 1.0])
    assert not _block.is_in_optimization([cas.MX.sym("x"), cas.DM(1)])
    assert not _block.is_in_optimization([1.0, onp.ones(3)])


def test_translation_knows_the_inputs_of_an_opti(monkeypatch):
    """
    Translating an array, the engine tells a model whether its inputs are of an `Opti` from the array's graph, without a
    search of CasADi's graph of those inputs: a block for an `Opti`'s variable, also with a symbol of the user's; the formula
    for the user's own symbols alone.
    """
    from aerosandbox.optimization import _casadi_engine

    x = asb.Opti().variable(init_guess=onp.ones(3))
    y = np.adopt(cas.MX.sym("y"))  # The user's own symbol
    searched = []
    symvar = cas.symvar
    monkeypatch.setattr(cas, "symvar", lambda e: searched.append(e.is_symbolic()) or symvar(e))
    of_opti = _casadi_engine.to_casadi(_get_solid_core_factor(x * y * Q[:3], x**2 + 0.1), flat=True)
    assert searched and all(searched)  # Only inputs themselves
    monkeypatch.undo()
    of_user = _casadi_engine.to_casadi(_get_solid_core_factor(y * Q[:3], y**2 + 0.1), flat=True)
    assert _block.count_calls(of_opti) == 1 and _block.count_calls(of_user) == 0
