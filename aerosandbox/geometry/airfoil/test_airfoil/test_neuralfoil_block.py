"""Tests of NeuralFoil as one block in optimizations, against the graph that NeuralFoil itself builds."""

import importlib
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, cast

import casadi as cas
import neuralfoil
import numpy as np
import pytest

import aerosandbox as asb
import aerosandbox.numpy as anp
from aerosandbox.geometry.airfoil import _neuralfoil_block, kulfan_airfoil
from aerosandbox.numpy._unsolved import Unsolved
from aerosandbox.optimization import _block, _casadi_engine

FORCES = ("CL", "CD", "CM", "CD_wave", "analysis_confidence")


def operating_points(opti, x):
    """Many operating points, far outside of the normal range, too."""
    n = x.shape[0] // 3
    airfoil = asb.KulfanAirfoil("naca2412")
    airfoil._only_forces = True
    return airfoil.get_aero_from_neuralfoil(
        alpha_deg=x[:n], Re=1e6 * x[n : 2 * n], mach=x[2 * n :], model_size="xsmall"
    )


def one_point_with_all_outputs(opti, x):
    aero = asb.Airfoil("e387").get_aero_from_neuralfoil(
        alpha_deg=x[0], Re=1e6 * x[1], mach=x[2], model_size="small"
    )
    return {k: aero[k] for k in (*FORCES, "Cpmin", "Top_Xtr", "Bot_Xtr", "mach_dd")}


def known_low_mach_without_360_deg_effects(opti, x):
    airfoil = asb.KulfanAirfoil("e387")
    airfoil._only_forces = True
    return airfoil.get_aero_from_neuralfoil(
        alpha_deg=x[:3],
        Re=np.array([1e5, 1e6, 1e7]),
        mach=0.1,
        model_size="xsmall",
        include_360_deg_effects=False,
    )


def transition(opti, x):
    return asb.KulfanAirfoil("naca2412").get_aero_from_neuralfoil(
        alpha_deg=np.array([-3.0, 1.0, 6.0]),
        Re=1e6,
        n_crit=x[0],
        xtr_upper=x[1],
        xtr_lower=x[2],
        model_size="xsmall",
    )


def beyond_the_limits(opti, x):
    """NeuralFoil takes a negative thickness or `n_crit` as 0, and a transition before 0 or after 1 as 0 or 1."""
    airfoil = asb.KulfanAirfoil("naca2412")
    airfoil.TE_thickness = x[0]
    return airfoil.get_aero_from_neuralfoil(
        alpha_deg=x[1],
        Re=1e6,
        n_crit=x[2],
        xtr_upper=x[3],
        xtr_lower=x[4],
        model_size="xsmall",
    )


def shape_and_flap(opti, x):
    airfoil = asb.KulfanAirfoil(
        lower_weights=x[:8],
        upper_weights=x[8:16],
        leading_edge_weight=x[16],
        TE_thickness=x[17],
    )
    return airfoil.get_aero_from_neuralfoil(
        alpha_deg=np.array([-2.0, 4.0]),
        Re=1e6,
        mach=0.5,
        model_size="xsmall",
        control_surfaces=[asb.ControlSurface(deflection_deg=x[18], hinge_point=x[19])],
    )


def airplane(opti, x):
    """The stack of airfoils that `AeroBuildup` uses, at two operating points."""
    airfoils = [asb.Airfoil("naca2412"), asb.Airfoil("e387"), asb.Airfoil("naca0010")]
    xsecs = [
        asb.WingXSec(
            xyz_le=[0.1 * i, i, 0],
            chord=x[2],
            airfoil=airfoil,
            control_surfaces=[asb.ControlSurface(deflection_deg=x[3])],
        )
        for i, airfoil in enumerate(airfoils)
    ]
    aero = asb.AeroBuildup(
        airplane=asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=xsecs)]),
        op_point=asb.OperatingPoint(
            velocity=x[0], alpha_deg=x[1] * np.array([1.0, 2.0])
        ),
        model_size="xsmall",
    ).run()
    return {k: aero[k] for k in ("CL", "CD", "Cm")}


def blended_airfoils(opti, x):
    """
    Between cross-sections with different airfoils, these are blended by fractions that depend on the chords, which are
    variables here. The block takes these fractions as inputs, also on a subdivided wing, where blends are blended again.
    """
    airfoils = [asb.Airfoil("naca2412"), asb.Airfoil("e387"), asb.Airfoil("naca0010")]
    xsecs = [
        asb.WingXSec(xyz_le=[0.1 * i, i, 0], chord=chord, airfoil=airfoil)
        for i, (chord, airfoil) in enumerate(zip([x[1], x[2], 0.3], airfoils))
    ]
    aero = asb.AeroBuildup(
        airplane=asb.Airplane(
            wings=[asb.Wing(symmetric=True, xsecs=xsecs).subdivide_sections(2)]
        ),
        op_point=asb.OperatingPoint(velocity=30, alpha_deg=x[0]),
        model_size="xsmall",
    ).run()
    return {k: aero[k] for k in ("CL", "CD", "Cm")}


def derivatives_in_the_model(opti, x):
    """If a constraint contains a derivative, then the optimizer needs third derivatives."""
    alpha, Re = x[0] * np.ones(2), 1e6 * x[1]
    aero = asb.KulfanAirfoil("e387").get_aero_from_neuralfoil(
        alpha_deg=alpha, Re=Re, model_size="xsmall"
    )
    return {
        "forward": cas.jtimes(aero["CL"], x, np.array([1.0, 0.0])),
        "reverse": cas.gradient(cas.sum(aero["CM"]), x),
    }


rng = np.random.default_rng(0)
naca2412 = asb.KulfanAirfoil("naca2412")


def slope_along_a_shape(opti, x):
    """
    A slope in the model with 11 active inputs, as in a stability derivative of an airplane with variable airfoils: the
    optimizer needs third derivatives along the direction of the slope, but not the tensors of all of them.
    """
    airfoil = asb.KulfanAirfoil(
        upper_weights=x[:8], lower_weights=naca2412.lower_weights, leading_edge_weight=x[8]
    )
    aero = airfoil.get_aero_from_neuralfoil(
        alpha_deg=x[9] + np.array([0.0, 4.0, 8.0]), Re=1e6 * x[10], model_size="xsmall"
    )
    direction = np.random.default_rng(2).normal(size=11)
    return {key: cas.jtimes(aero[key], x, direction) for key in ("CL", "CM")}


def asked_by_neuralfoil(opti, x):
    """
    NeuralFoil's own inputs and outputs, with its boundary layer, at two points, all inputs variables, beyond the Mach
    numbers of its training: what NeuralFoil's public functions ask of unknowns of an optimization (`__neuralfoil__()`).
    """
    x = anp.adopt(x)
    inputs = [*(x[i] for i in range(18)), x[18] + np.array([0.0, 4.0]), 1e6 * x[19], *(x[i] for i in range(20, 24))]
    return {"outputs": x.__neuralfoil__(inputs, "xsmall", True)}


def asked_by_neuralfoil_without_boundary_layer(opti, x):
    """The same without the boundary layer, at one point, with some inputs numbers, for another size."""
    x = anp.adopt(x)
    inputs = [*(x[i] for i in range(8)), *naca2412.lower_weights, 0.1, 0.0, x[8], 1e6, 0.2, x[9], 1.0, 1.0]
    return {"outputs": x.__neuralfoil__(inputs, "medium", False)}


CASES = {
    operating_points: np.concatenate(
        [
            rng.uniform(-200, 200, 12),
            10 ** rng.uniform(-3, 2, 12),
            rng.uniform(0, 2, 12),
        ]
    ),
    one_point_with_all_outputs: np.array([5.0, 0.3, 0.4]),
    known_low_mach_without_360_deg_effects: np.array([-4.0, 3.0, 12.0]),
    transition: np.array([7.0, 0.3, 0.6]),
    beyond_the_limits: np.array([-0.002, 3.0, -1.0, -0.1, 1.2]),
    shape_and_flap: np.concatenate(
        [
            naca2412.lower_weights + rng.normal(0, 0.02, 8),
            naca2412.upper_weights + rng.normal(0, 0.02, 8),
            [0.1, 0.002, 8.0, 0.7],
        ]
    ),
    airplane: np.array([50.0, 3.0, 0.5, 5.0]),
    derivatives_in_the_model: np.array([3.0, 0.5]),
    blended_airfoils: np.array([3.0, 0.8, 0.5]),
    slope_along_a_shape: np.r_[naca2412.upper_weights, 0.1, 2.0, 0.5],
    asked_by_neuralfoil: np.r_[
        naca2412.upper_weights, naca2412.lower_weights, 0.1, 0.002, 3.0, 0.5, 0.75, 7.0, 0.6, 0.9
    ],
    asked_by_neuralfoil_without_boundary_layer: np.r_[naca2412.upper_weights, 5.0, 8.0],
}


def differentiate(model, x_value):
    """Return the values of a model, their Jacobian, and the Hessian of a weighted sum of them."""
    opti = cas.Opti()
    variable = opti.variable(len(x_value))
    outputs = cas.veccat(*model(opti, variable).values())
    weights = np.random.default_rng(1).normal(size=outputs.numel())
    hessian, _ = cas.hessian(cas.dot(weights, outputs), variable)
    expressions = [outputs, cas.jacobian(outputs, variable), hessian]
    function = cas.Function("f", [variable], [cas.densify(e) for e in expressions])
    return [np.array(y) for y in function(x_value)], function


def use_graph_of_neuralfoil(monkeypatch):
    """Make NeuralFoil build its own CasADi graph in optimizations: later versions put a block of their own there."""
    try:
        _casadi_block = importlib.import_module("neuralfoil._casadi_block")
    except ImportError:  # Versions without a block build the graph
        return
    monkeypatch.setattr(_casadi_block, "is_in_optimization", lambda inputs: False)


def compare(monkeypatch, model, x_value):
    """Compare the block with the graph of NeuralFoil, and return the values, Jacobian and Hessian."""
    results, function = differentiate(model, x_value)
    monkeypatch.setattr(_neuralfoil_block, "is_in_optimization", lambda inputs: False)
    use_graph_of_neuralfoil(monkeypatch)
    expected_results, graph = differentiate(model, x_value)
    monkeypatch.undo()
    assert function.n_instructions() < graph.n_instructions()
    for result, expected in zip(results, expected_results):
        scale = np.nanmax(np.abs(expected), axis=1, initial=1e-9, keepdims=True)
        np.testing.assert_allclose(result / scale, expected / scale, rtol=0, atol=1e-9)
    return results


@pytest.mark.parametrize("model", CASES, ids=lambda model: model.__name__)
def test_equals_graph_of_neuralfoil(monkeypatch, model):
    results = compare(monkeypatch, model, CASES[model])
    assert all(np.all(np.isfinite(result)) for result in results)


def test_third_derivatives_along_directions(monkeypatch):
    """The block computes the third derivatives of a slope along its directions itself, not with NeuralFoil's graph."""
    _, function = differentiate(slope_along_a_shape, CASES[slope_along_a_shape])
    functions = [f for f in function.find_functions() if "neuralfoil" in f.name()]
    assert functions and all(f.class_name() == "CallbackInternal" for f in functions)


def test_jacobian_of_a_slope_makes_no_graph(monkeypatch):
    """
    The Jacobian of a slope in the model, such as of a stability derivative, comes from the jets alone: the derivatives of
    the graph of NeuralFoil's formulas took seconds to make on a real problem. A Hessian makes them, and the block's
    derivatives have their sparsities, as CasADi makes them.
    """
    made, derivative_graph = [], _block._derivative_graph
    monkeypatch.setattr(_block, "_derivative_graph", lambda *args: made.append(args) or derivative_graph(*args))
    opti = cas.Opti()
    x = opti.variable(11)
    airfoil = asb.KulfanAirfoil(upper_weights=x[:8], lower_weights=naca2412.lower_weights, leading_edge_weight=x[8])
    aero = airfoil.get_aero_from_neuralfoil(alpha_deg=x[9] + np.arange(5.0), Re=1e6 * x[10], model_size="xsmall")
    slope = cas.jtimes(aero["CL"], x, np.linspace(1, 2, 11))  # (Blocks of 5 points, which other tests do not make)
    x_value = CASES[slope_along_a_shape]
    assert np.all(np.isfinite(cas.Function("f", [x], [cas.densify(cas.jacobian(slope, x))])(x_value)))
    assert not made
    cas.Function("f", [x], [cas.densify(cas.hessian(cas.sum1(slope), x)[0])])(x_value)
    assert made
    contractions = [f for f in _block._live.values() if isinstance(f, _block._Contraction) and f.block.key[0] == 5]
    assert contractions

    def sparsities(f):
        patterns = [*map(f.sparsity_in, range(f.n_in())), *map(f.sparsity_out, range(f.n_out()))]
        return [(s.size1(), s.size2(), s.get_triplet()) for s in patterns]

    for contraction in contractions:
        assert sparsities(contraction) == sparsities(contraction.reference)


def angles_of_shape(shape: tuple):
    """
    A slope with 11 active inputs, as `slope_along_a_shape()`, and a sensitivity, at angles of attack of this shape:
    arrays of an optimization, whose shapes are NumPy's, unlike those of CasADi's matrices.
    """

    def model(opti, x):
        v = anp.adopt(x)
        airfoil = asb.KulfanAirfoil(
            upper_weights=v[:8], lower_weights=naca2412.lower_weights, leading_edge_weight=v[8]
        )
        offsets = np.linspace(0.0, 8.0, int(np.prod(shape))).reshape(shape)
        aero = airfoil.get_aero_from_neuralfoil(alpha_deg=v[9] + offsets, Re=1e6 * v[10], model_size="xsmall")
        assert aero["CL"].shape == shape
        CL, CM = (_casadi_engine.to_casadi(aero[key], flat=True) for key in ("CL", "CM"))
        direction = np.random.default_rng(2).normal(size=11)
        return {"CL": CL, "slope": cas.jtimes(CL, x, direction), "reverse": cas.gradient(cas.sum1(CM), x)}

    return model


# 32 points are as many as the stations of NeuralFoil's boundary layer: the pressures at the crests take a vector of
# these and a column of the points, which arrays of an optimization refused as a pair of the same length.
@pytest.mark.parametrize("shape", [(), (32,), (32, 1), (1, 32), (8, 4), (3, 2)], ids=str)
def test_shapes_of_inputs(monkeypatch, shape):
    """
    At each shape of inputs, the block's values, Jacobian and Hessian equal those of NeuralFoil's graph, and the sparsities
    of the Jacobian and the Hessian, from the block's sparsities forward and in reverse, hold all of their non-zeros.
    """
    model, x_value = angles_of_shape(shape), CASES[slope_along_a_shape]
    _, jacobian, hessian = compare(monkeypatch, model, x_value)
    for mode in (0, 1):  # Forward, reverse
        opti = cas.Opti()
        x = opti.variable(len(x_value))
        outputs = cas.veccat(*model(opti, x).values())
        weights = np.random.default_rng(1).normal(size=outputs.numel())
        for output, expected in ((outputs, jacobian), (cas.gradient(cas.dot(weights, outputs), x), hessian)):
            f = cas.Function("f", [x], [output], {"ad_weight_sp": mode})
            pattern = np.array(cas.DM(f.jac_sparsity(0, 0), 1))
            assert pattern.shape == expected.shape
            assert np.all(pattern[expected != 0])


@pytest.mark.parametrize("in_parts", [False, True])
def test_jets_equal_tensors(monkeypatch, in_parts):
    """
    The jets along directions give the second and third derivatives of the tensors, also where inputs are NaN or inf, and
    also when they run in parts of points, for less memory.
    """
    if in_parts:
        monkeypatch.setattr(_neuralfoil_block, "JETS_BYTES", 1)  # One point in each part
    model, active, n = _neuralfoil_block._NeuralFoil("xsmall"), (3, 16, 18, 19), 4
    X = np.zeros((_neuralfoil_block.N_COLUMNS, n))
    X[:8] = np.asarray(naca2412.upper_weights, dtype=float)[:, None]
    X[8:16] = np.asarray(naca2412.lower_weights, dtype=float)[:, None]
    X[16:23] = np.array([0.1, 0.002, 3.0, 1e6, 9.0, 1.0, 1.0])[:, None]
    X[18, 1], X[19, 2], X[3, 3] = np.nan, np.inf, -np.inf
    generator = np.random.default_rng(3)
    directions = generator.normal(size=(2, n, len(active)))
    g = generator.normal(size=(n, _neuralfoil_block.N_OUTPUTS))
    with np.errstate(all="ignore"):
        Y, D1, D2, D3 = model.tensors(X.tobytes(), n, active)
        (Y_jets, J, dJ), sweep = model.jets(X.tobytes(), n, active, directions)
        (H, dH_0), (H_1, dH_1) = sweep.hessians([(g, 0), (g, 1)])
    assert isinstance(sweep, _neuralfoil_block._PartedSweep) == in_parts
    np.testing.assert_array_equal(H, H_1)
    expected = [
        Y,
        D1,
        np.einsum("knb,nabo->knao", directions, D2),
        np.einsum("nabo,no->nab", D2, g),
        np.einsum("knc,nabco,no->knab", directions, D3, g),
    ]
    for result, value in zip([Y_jets, J, dJ, H, np.stack([dH_0, dH_1])], expected):
        good = slice(0, 1)  # The point with good inputs: the others give NaN in both, or the same infinite values
        scale = np.max(np.abs(value[..., good, :, :] if value.ndim == 4 else value[good]))
        np.testing.assert_allclose(result / scale, value / scale, rtol=0, atol=1e-10)


def test_values_alone():
    """
    A run without slopes, for the optimizer's values alone, gives the outputs of one with them, to the bit, and continues
    to the same slopes and Hessians, also where inputs are NaN or inf.
    """
    model, active, n = _neuralfoil_block._NeuralFoil("xsmall"), (3, 16, 18, 19, 32), 3
    X = np.zeros((_neuralfoil_block.N_COLUMNS, n))
    X[:8] = np.asarray(naca2412.upper_weights, dtype=float)[:, None]
    X[8:16] = np.asarray(naca2412.lower_weights, dtype=float)[:, None]
    X[16:23] = np.array([[0.1, 0.002, a, 1e6, 9.0, 1.0, 1.0] for a in (-4.0, 3.0, 12.0)]).T
    X[33:41] = 0.01  # A blend
    for bad in (False, True):
        if bad:
            X[18, 1], X[19, 2] = np.nan, np.inf
        g = np.random.default_rng(4).normal(size=(n, _neuralfoil_block.N_OUTPUTS))
        with np.errstate(all="ignore"):
            (Y, *_), values = model.run(X.tobytes(), n, ())
            (Y_with_slopes, J, *_), sweep = model.run(X.tobytes(), n, active)
            (Y_continued, J_continued, *_), continued = values.with_slopes(active)
            H, H_continued = sweep.hessian(g), continued.hessian(g)
        for result, expected in ((Y, Y_with_slopes), (Y_continued, Y), (J_continued, J), (H_continued, H)):
            np.testing.assert_array_equal(result, expected)


def test_values_then_jacobian(monkeypatch):
    """
    Without `eager` runs (after a rejected trial, see `_NewestRuns`), values take a run without slopes, and the Jacobian
    at the same point continues it. With them, values take a run with slopes, which the Jacobian reuses. Both give the
    same numbers.
    """
    actives, run = [], _neuralfoil_block._NeuralFoil.run

    def counted(self, X, n, active):
        actives.append(active)
        return run(self, X, n, active)

    monkeypatch.setattr(_neuralfoil_block._NeuralFoil, "run", counted)
    _block.forget_runs()
    opti = cas.Opti()
    x = opti.variable(2)
    CL = naca2412.get_aero_from_neuralfoil(alpha_deg=x[0] + np.arange(3.0), Re=1e6 * x[1], model_size="xsmall")["CL"]
    values, jacobian = (cas.Function("f", [x], [cas.densify(e)]) for e in (CL, cas.jacobian(CL, x)))
    results = []
    for eager in (False, True):
        monkeypatch.setattr(_block.newest_runs, "eager", eager)
        results.append([np.array(f([3.0, 0.5])) for f in (values, jacobian, values)])
        _block.forget_runs()
    assert len(actives) == 2 and actives[0] == () and len(actives[1]) == 2
    for result, expected in zip(*results):
        np.testing.assert_array_equal(result, expected)
    assert np.all(np.isfinite(results[0][1]))


def test_pressures_only_where_read(monkeypatch):
    """
    At Mach numbers known to be low, a stack of airfoils needs no pressures: its block leaves them out (0), and gives the
    same other outputs, to the bit.
    """
    get_block, models = _block._get_block, []

    def record(*args, **kwargs):
        models.append(args[4])
        return get_block(*args, **kwargs)

    monkeypatch.setattr(_block, "_get_block", record)
    differentiate(known_low_mach_without_360_deg_effects, CASES[known_low_mach_without_360_deg_effects])
    assert models and not any(model.pressures for model in models)
    X = np.zeros((_neuralfoil_block.N_COLUMNS, 3))
    X[:8] = np.asarray(naca2412.upper_weights, dtype=float)[:, None]
    X[8:16] = np.asarray(naca2412.lower_weights, dtype=float)[:, None]
    X[16:23] = np.array([[0.1, 0.002, a, 1e6, 9.0, 1.0, 1.0] for a in (-4.0, 3.0, 12.0)]).T
    with_pressures, without = (
        _neuralfoil_block._NeuralFoil("xsmall", pressures).tensors(X.tobytes(), 3, (18, 19)) for pressures in (True, False)
    )
    pressures = [_neuralfoil_block.OUTPUTS.index(key) for key in ("Cpmin", "Cp_crest")]
    for a, b in zip(with_pressures, without):
        np.testing.assert_array_equal(np.delete(a, pressures, axis=-1), np.delete(b, pressures, axis=-1))
        assert np.all(b[..., pressures] == 0) and np.all(a[..., pressures[0]] != 0)


def test_jets_or_tensors():
    """The cheaper of the two, by the numbers of active inputs and of directions; above `max_active`, the jets."""

    def uses_jets(n_active, n_directions):
        block = SimpleNamespace(key=(28, _neuralfoil_block._NeuralFoil("xsmall"), tuple(range(n_active))))
        block.n_directions = n_directions
        return _block._uses_jets(cast(Any, block))

    assert [uses_jets(2, 1), uses_jets(2, 5), uses_jets(4, 3), uses_jets(4, 5), uses_jets(6, 5), uses_jets(11, 9)] == [
        False, False, True, False, True, True
    ]


def test_blends_are_one_input(monkeypatch):
    """The 18 Kulfan parameters of blended airfoils depend on one fraction each, which is the only input for them."""
    get_block, actives = _block._get_block, []

    def record(*args, **kwargs):
        actives.append(args[5])
        return get_block(*args, **kwargs)

    monkeypatch.setattr(_block, "_get_block", record)
    differentiate(blended_airfoils, CASES[blended_airfoils])
    assert actives and all(32 in active and 18 <= min(active) for active in actives)
    assert max(max(active) for active in actives) == 32  # The directions are numbers


def test_nan(monkeypatch):
    """The optimizer may try bad inputs, such as NaN and Reynolds numbers of zero or less. Other points stay good."""
    x_value = np.array([np.nan, 3, 3, 3, 1, -1, 0, 1, 0.3, 0.3, 0.3, 0.3])
    values, _, _ = compare(monkeypatch, operating_points, x_value)
    is_good = np.isfinite(values.reshape(len(FORCES), 4))
    np.testing.assert_array_equal(is_good[1], [False, False, False, True])


# Kulfan weights where NeuralFoil's CD overflows to inf at alpha = 90 degrees
LOWER = [-6.572, -299.858, -246.97, -220.948, -212.552, -217.176, -225.295, -220.247]
UPPER = [6.2011, 299.097, 246.753, 220.869, 212.58, 217.205, 225.442, 220.186]


def derivatives_at_guess(opti: asb.Opti) -> list[np.ndarray]:
    """The gradient and Hessian of the objective at the initial guess, in the variables of the solver (scaled)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        opti.solve(verbose=False, max_iter=0, on_failure="last")
    engine = opti._engine
    assert isinstance(engine, _casadi_engine.CasadiEngine)
    f, z, p = (engine._nlp[key] for key in "fxp")
    function = cas.Function("d", [z, p], [cas.gradient(f, z), cas.hessian(f, z)[0]])
    z_value = _casadi_engine._to_vector(opti._problem.variables, opti.initial()._values)
    return [np.array(d) for d in function(z_value, [])]


def test_overflow():
    """
    Where CD overflows, a zero times anything is 0, as in NeuralFoil's own block: the other outputs, and all derivatives
    of the confidence, stay finite.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=np.array([*UPPER, *LOWER, 0.0, 90.0]))
    airfoil = asb.KulfanAirfoil(
        upper_weights=x[:8], lower_weights=x[8:16], leading_edge_weight=x[16]
    )
    aero = airfoil.get_aero_from_neuralfoil(
        alpha_deg=x[17], Re=227540.9, model_size="xlarge"
    )
    opti.minimize(aero["analysis_confidence"])
    gradient, hessian = derivatives_at_guess(opti)
    np.testing.assert_array_equal(gradient, 0.0)
    assert np.isfinite(hessian).all()
    sol = opti.solve(verbose=False, max_iter=0, on_failure="last")
    assert np.isfinite([sol(aero[key]) for key in ("CL", "CD", "CM")]).all()

    # The block's own outputs are NeuralFoil's
    inputs = [*UPPER, *LOWER, 0.0, 0.0, 90.0, 227540.9, 9.0, 1.0, 1.0, *[0.0] * 9]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Y = _neuralfoil_block._to_numbers([*inputs, 0.0, *[0.0] * 32], "xlarge")
        expected = neuralfoil.get_aero_from_kulfan_parameters(
            dict(
                upper_weights=np.array(UPPER),
                lower_weights=np.array(LOWER),
                leading_edge_weight=0.0,
                TE_thickness=0.0,
            ),
            alpha=90.0,
            Re=227540.9,
            n_crit=9.0,
            model_size="xlarge",
        )
    outputs = dict(zip(_neuralfoil_block.OUTPUTS, Y[0]))
    assert outputs["CD"] == expected["CD"] == np.inf
    for key in ("analysis_confidence", "CL", "CM"):
        assert outputs[key] == pytest.approx(float(expected[key]), abs=1e-9)


def test_overflow_of_a_derivative():
    """There, the derivatives of a slope of the block, as a limit on a stability derivative needs, stay finite too."""
    opti = asb.Opti()
    x = opti.variable(init_guess=np.array([0.0, 0.0, 90.0]))
    airfoil = asb.KulfanAirfoil(
        upper_weights=UPPER, lower_weights=LOWER, leading_edge_weight=x[0], TE_thickness=x[1]
    )

    def get_CL(alpha):
        return airfoil.get_aero_from_neuralfoil(
            alpha_deg=alpha, Re=227540.9, model_size="xlarge", include_360_deg_effects=False
        )["CL"]

    opti.minimize(anp.gradient_of(get_CL, x[2]))
    for d in derivatives_at_guess(opti):
        assert np.isfinite(d).all()


def test_zero_rule_of_taylor():
    """With the rule for zeros, as `_Jet`, a slope of 0 times an infinite curvature is 0 in the jets along one input too."""
    jet = _neuralfoil_block._Taylor(zero_rule=True, order=3)
    with np.errstate(invalid="ignore", over="ignore"):
        for d2 in (np.inf, -np.inf):
            x = _neuralfoil_block._TaylorVariable(np.array([[1.0]]), np.array([[0.0]]), np.array([[d2]]), np.array([[0.0]]))
            y = jet.elementwise(x, np.array([[2.0]]), np.array([[0.0]]), np.array([[3.0]]), np.array([[4.0]]))
            assert all(np.all(np.asarray(d) == 0) for d in (y.d1, y.d2, y.d3))


def test_overflow_with_numbers():
    """There, the flow is all separated: the blend gives NeuralFoil's infinite CD a weight of exactly 0."""
    airfoil = asb.KulfanAirfoil(
        upper_weights=UPPER, lower_weights=LOWER, leading_edge_weight=0.0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        aero = airfoil.get_aero_from_neuralfoil(
            alpha_deg=90.0, Re=227540.9, model_size="xlarge"
        )
    assert 1 < aero["CD"] < 3
    assert np.isfinite(aero["CM"])


def test_many_points(monkeypatch):
    """Many points go into several blocks, and their Hessians also work after the memory for them was freed."""
    model, x_value = operating_points, CASES[operating_points]
    monkeypatch.setattr(_neuralfoil_block, "N_POINTS", 5)
    expected = compare(monkeypatch, model, x_value)
    runs = _block.newest_runs.inputs
    _block.forget_runs()
    monkeypatch.setattr(_neuralfoil_block, "N_POINTS", 5)
    _, function = differentiate(model, x_value)
    assert [n for _, n, *_ in runs] == [5, 5, 2]
    for results in runs.values():
        results["run"] = results["run"][0], None
    for result, expected_result in zip(function(x_value), expected):
        np.testing.assert_array_equal(result, expected_result)


def make_problem():
    opti = asb.Opti()
    alpha = opti.variable(init_guess=3, lower=-5, upper=12)
    chord = opti.variable(init_guess=1, lower=0.1)
    Re = opti.parameter(1e6)
    aero = asb.Airfoil("naca2412").get_aero_from_neuralfoil(
        alpha_deg=alpha, Re=Re * chord, model_size="xsmall"
    )
    aero["Re"] = Re * chord
    opti.minimize(aero["CD"] / aero["CL"] + 0.01 * chord + 0.001 / chord)
    return opti, alpha, Re, aero


def test_fourth_derivatives():
    """
    The block has derivatives up to the third. A limit on a second derivative needs fourth ones in the Hessian: those come
    from NeuralFoil's own formulas, so the solve is the same as without the exact Hessian.
    """
    opti = asb.Opti()
    alpha = opti.variable(init_guess=3.0)

    def get_CL(alpha):
        airfoil = asb.KulfanAirfoil("e387")
        return airfoil.get_aero_from_neuralfoil(
            alpha_deg=alpha, Re=1e6, model_size="xsmall"
        )["CL"]

    curvature = anp.gradient_of(lambda alpha: anp.gradient_of(get_CL, alpha), alpha)
    opti.subject_to(curvature >= -0.012)
    opti.minimize((alpha - 12) ** 2)
    sol = opti.solve(verbose=False)
    expected = opti.solve(verbose=False, exact_hessian=False)
    assert sol(curvature) == pytest.approx(-0.012, abs=1e-8)
    assert sol(alpha) == pytest.approx(expected(alpha), abs=1e-6)


def build_problem() -> asb.Opti:
    """`make_problem()` for `solve_multistart(build=...)`, which pickles it into new processes."""
    return make_problem()[0]


def test_optimization(monkeypatch):
    """All ways to solve a problem give the same optimum."""
    monkeypatch.setattr(_neuralfoil_block, "is_in_optimization", lambda inputs: False)
    opti, alpha, _, aero = make_problem()
    sol = opti.solve(verbose=False)
    alpha_opt, CM_opt = sol(alpha), sol(aero["CM"])
    monkeypatch.undo()

    opti, alpha, Re, aero = make_problem()
    assert _neuralfoil_block.is_in_graph(opti.f)
    for options in ({}, {"expand": True}, {"jit": True}):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sol = opti.solve(verbose=False, **options)
        assert any("`jit=True` has no effect" in str(w.message) for w in caught) == (
            "jit" in options
        )
        assert sol(alpha) == pytest.approx(alpha_opt, rel=1e-7)
        assert sol(aero["CM"]) == pytest.approx(CM_opt, rel=1e-7)
    # (NeuralFoil's path has kinks of its own, which check() lists: the wrap of the angle of attack, and others)
    assert [p for p in opti.check()["problems"] if p["kind"] != "kink"] == []
    sweep = opti.solve_sweep({Re: np.array([5e5, 1e6])}, verbose=False)
    assert sweep[1](alpha) == pytest.approx(alpha_opt, rel=1e-7)
    for sol in opti.solve_multistart(n_starts=2, verbose=False):
        assert sol(alpha) == pytest.approx(alpha_opt, rel=1e-6)
    # The block works in processes: copies of this one on Linux, or elsewhere new ones that build the problem again
    opti, alpha, _, aero = make_problem()
    build = None if sys.platform.startswith("linux") else build_problem
    for sol in opti.solve_multistart(n_starts=3, spread=0.1, verbose=False, processes=2, build=build):
        assert sol(alpha) == pytest.approx(alpha_opt, rel=1e-6)
        assert sol(aero["CM"]) == pytest.approx(CM_opt, rel=1e-6)


@pytest.fixture
def judge_again():
    """Judge the version of NeuralFoil again, before and after the test."""
    kulfan_airfoil._judge_neuralfoil.cache_clear()
    yield
    kulfan_airfoil._judge_neuralfoil.cache_clear()


@pytest.mark.parametrize("module", ["_casadi_block", "_casadi_arrays"])
def test_needs_neuralfoil_with_its_steps(monkeypatch, judge_again, module):
    """
    The block runs NeuralFoil's own steps, which came with NeuralFoil 0.4.5, and AeroSandbox needs 0.4.11, which computes
    the matrices of CasADi with operations of its own: an older one fails clearly.
    """
    monkeypatch.setitem(sys.modules, f"neuralfoil.{module}", None)
    monkeypatch.delitem(sys.modules, _neuralfoil_block.__name__)
    if module == "_casadi_block":
        with pytest.raises(ImportError, match="NeuralFoil 0.4.11"):
            importlib.import_module(_neuralfoil_block.__name__)
    with pytest.raises(ImportError, match="NeuralFoil 0.4.11.*wrong numbers"):  # Analyses, too
        asb.Airfoil("naca2412").get_aero_from_neuralfoil(alpha_deg=3, Re=1e6)
    with pytest.raises(ImportError, match="NeuralFoil 0.4.11"):  # A copy without its version: by what it has
        kulfan_airfoil._judge_neuralfoil("unknown")


@pytest.mark.parametrize(
    "version, runs_steps",
    [("0.4.5", True), ("0.4.12", True), ("unknown", True), ("0.5.0", False), ("0.5.0rc1", False), ("1.0", False)],
)
def test_version_of_neuralfoil(version, runs_steps, judge_again):
    """NeuralFoil keeps the protocol of its block steps through 0.4.x."""
    assert kulfan_airfoil._judge_neuralfoil(version) is runs_steps


def test_neuralfoil_0_5_uses_its_own_formulas(monkeypatch, judge_again):
    """From NeuralFoil 0.5 on, whose block steps may change, NeuralFoil's own formulas give the same results."""
    opti, alpha, _, aero = make_problem()
    alpha_opt = opti.solve(verbose=False)(alpha)

    def get_CL(alpha):
        return asb.KulfanAirfoil("e387").get_aero_from_neuralfoil(
            alpha_deg=alpha, Re=1e6, model_size="xsmall"
        )["CL"]

    CL_a = anp.gradient_of(get_CL, 3.0)  # Numbers with derivatives

    def refuse(*args):
        raise AssertionError("the block")

    monkeypatch.setattr(neuralfoil, "__version__", "0.5.0")
    monkeypatch.setattr(_neuralfoil_block, "_run", refuse)
    kulfan_airfoil._warn_of_neuralfoil_without_block.cache_clear()
    with pytest.warns(UserWarning, match="newer than this AeroSandbox"):
        opti, alpha, _, aero = make_problem()
    assert not _neuralfoil_block.is_in_graph(opti.f)
    assert opti.solve(verbose=False)(alpha) == pytest.approx(alpha_opt, rel=1e-7)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # None for numbers
        assert anp.gradient_of(get_CL, 3.0) == pytest.approx(CL_a, rel=1e-12)


def test_threads():
    model = operating_points
    _, function = differentiate(model, CASES[model])
    points = [CASES[model] * (1 + 0.01 * i) for i in range(40)]
    with ThreadPoolExecutor(4) as executor:
        results = list(executor.map(function, points))
    for result, point in zip(results, points):
        np.testing.assert_array_equal(result[2], function(point)[2])


def test_memory():
    """Problems share their blocks, and free the results of the last evaluations."""
    for i in range(3):
        opti, _, _, aero = make_problem()
        sol = opti.solve(verbose=False)
        assert len(_block.newest_runs.inputs) == 0
        sol(aero["CL"])
        if i == 0:
            n_blocks = len(_block._blocks)
    assert len(_block._blocks) == n_blocks
    assert len(_block.newest_runs.inputs) == 0


def test_bounds_reuse_only_identical_neuralfoil_inputs_within_one_check(monkeypatch):
    """Four probes that don't move the airfoil, then one that does. No reuse across checks or after errors."""
    opti = asb.Opti()
    chords = opti.variable(init_guess=np.ones(4), lower=0)
    alpha = opti.variable(init_guess=3, lower=-5)
    Re = opti.parameter(1e6)
    CL = naca2412.get_aero_from_neuralfoil(alpha_deg=alpha, Re=Re, model_size="xsmall")["CL"]
    opti.minimize(CL + anp.sum(chords**2))
    seen: list[bytes] = []
    run = _neuralfoil_block._NeuralFoil.run

    def counted(self, X, n, active):
        if not active:
            seen.append(X)
        return run(self, X, n, active)

    monkeypatch.setattr(_neuralfoil_block._NeuralFoil, "run", counted)
    runs = _block.newest_runs
    for reynolds in (1e6, 1e6, 2e6):
        assert not opti.check(bounds=True, parameter_mapping={Re: reynolds})["bounds"]
        assert not runs.inputs and not runs.before and not runs.with_tensors and runs.eager
        assert runs.calls is None and runs.exact_hessian and not _casadi_engine._evaluators
    assert len(seen) == 6 and seen[:2] == seen[2:4] and len(set(seen)) == 4
    assert opti.initial()(Re) == 1e6


def test_bounds_during_solve_keep_the_solvers_settings():
    other, *_ = make_problem()
    opti = asb.Opti()
    x = opti.variable(init_guess=0.5)
    opti.minimize((x - 1) ** 2)
    checked = []

    def check(i):
        if i == 0:
            runs = _block.newest_runs
            calls = runs.calls
            assert calls is not None and not runs.exact_hessian
            checked.append(other.check(bounds=True)["bounds"])
            assert runs.calls == calls and not runs.exact_hessian

    assert opti.solve(callback=check, exact_hessian=False, verbose=False)(x) == pytest.approx(1.0)
    assert checked == [[]]
    assert not _block.newest_runs.inputs and not _casadi_engine._evaluators


def test_a_callback_reuses_its_function_and_the_runs():
    """
    `opti.value(...)` in a callback, in each iteration: the function made for the first evaluation serves all others, the
    solver's runs at the iterate stay for it, and its last values are those of `sol(...)`. The solve is the same, and keeps
    no function afterwards. `opti.x` and `opti.g`, changed in place, change only themselves.
    """
    opti, _, _, aero = make_problem()
    opti.subject_to(aero["CL"] >= 0.8)
    values, functions, n_runs = [], [], []

    def callback(i):
        values.append(opti.value([opti.x, opti.g, opti.f, aero["CD"]]))
        functions.append([kept[-1] for kept in _casadi_engine._evaluators.values()])
        n_runs.append(len(_block.newest_runs.inputs))

    sol = opti.solve(verbose=False, exact_hessian=False, callback=callback)
    assert len(values) == sol.iterations + 1 > 3
    assert all(len(made) == 1 and made[0] is functions[0][0] for made in functions)
    assert min(n_runs) > 0
    assert len(_block.newest_runs.inputs) == len(_casadi_engine._evaluators) == 0
    for got, expected in zip(values[-1], sol([opti.x, opti.g, opti.f, aero["CD"]])):
        np.testing.assert_array_equal(got, expected)

    x_sol, g_sol, x_start = sol(opti.x), sol(opti.g), opti.initial()(opti.x)
    x, g = opti.x, opti.g
    x[0] = 100.0
    g.fill(0.0)
    assert sol(x)[0] == 100 and np.all(sol(g) == 0)
    np.testing.assert_array_equal(sol(opti.x), x_sol)
    np.testing.assert_array_equal(sol(opti.g), g_sol)
    np.testing.assert_array_equal(opti.initial()(opti.x), x_start)
    np.testing.assert_array_equal(opti.solve(verbose=False, exact_hessian=False)(opti.x), x_sol)


def test_neuralfoil_itself_takes_variables():
    """
    NeuralFoil has a way of its own for CasADi's matrices, whose shapes differ. A variable must not pass for one, also
    after a solve, when CasADi is loaded.
    """
    asb.Opti().solve(verbose=False)
    k = asb.KulfanAirfoil("naca0012").kulfan_parameters
    w = asb.Opti().variable(init_guess=k["upper_weights"])
    aero = neuralfoil.get_aero_from_kulfan_parameters(
        dict(k, upper_weights=w), alpha=5, Re=1e6
    )
    expected = neuralfoil.get_aero_from_kulfan_parameters(k, alpha=5, Re=1e6)
    assert asb.numpy.get_value(aero["CL"]) == pytest.approx(expected["CL"], rel=1e-12)


@pytest.mark.parametrize("include_boundary_layer", [False, True])
def test_neuralfoil_asks_for_the_block(monkeypatch, include_boundary_layer):
    """
    NeuralFoil's public function, with unknowns of an `Opti` among its inputs, asks them for its outputs as one block: the
    same results, keys and shapes as from its own steps, for variables of the shape, the angle and `n_crit`.
    """
    calls = []
    ask = Unsolved.__neuralfoil__
    monkeypatch.setattr(Unsolved, "__neuralfoil__", lambda *args: calls.append(1) or ask(*args))
    opti = asb.Opti()
    k = naca2412.kulfan_parameters
    shape = dict(k, upper_weights=opti.variable(init_guess=k["upper_weights"]))
    alpha, n_crit = opti.variable(init_guess=np.array([2.0, 5.0])), opti.variable(init_guess=7.0)

    def evaluate():
        return neuralfoil.get_aero_from_kulfan_parameters(
            shape, alpha, 1e6, n_crit=n_crit, model_size="xsmall", include_boundary_layer=include_boundary_layer
        )

    aero = evaluate()
    if not calls:
        pytest.skip("This NeuralFoil computes in its own steps")
    assert _neuralfoil_block.is_in_graph(cas.veccat(aero["CL"]))
    monkeypatch.undo()
    monkeypatch.delattr(Unsolved, "__neuralfoil__")
    expected = evaluate()

    def leaves(tree, path=()):
        for key, value in tree.items():
            yield from leaves(value, (*path, key)) if isinstance(value, dict) else [((*path, key), value)]

    assert [path for path, _ in leaves(aero)] == [path for path, _ in leaves(expected)]
    for (_, value), (_, expected_value) in zip(leaves(aero), leaves(expected)):
        assert np.shape(value) == np.shape(expected_value)
        np.testing.assert_allclose(anp.get_value(value), anp.get_value(expected_value), rtol=1e-12, atol=1e-15)


def test_block_of_neuralfoil_declines_what_it_does_not_know():
    """
    The block takes NeuralFoil's inputs and outputs as NeuralFoil specifies them for 0.4.x, and declines an option of a
    later NeuralFoil, so that NeuralFoil computes in its own steps.
    """
    assert _neuralfoil_block.HAS_OWN_LAYOUT
    x = asb.Opti().variable(init_guess=3.0)
    inputs = [*naca2412.upper_weights, *naca2412.lower_weights, 0.1, 0.0, x, 1e6, 0.0, 9.0, 1.0, 1.0]
    assert np.shape(x.__neuralfoil__(inputs, "xsmall", False)) == (6,)
    assert x.__neuralfoil__(inputs, "xsmall", False, a_later_option=True) is NotImplemented


def test_functions_of_users():
    """Outside of an optimization, graphs stay graphs, so CasADi can save them and expand them to SX."""
    alpha = cas.MX.sym("alpha")
    aero = asb.Airfoil("naca2412").get_aero_from_neuralfoil(alpha_deg=alpha, Re=1e6)
    function = cas.Function("CL", [alpha], [aero["CL"]])
    copies = [
        cas.Function.deserialize(function.serialize()),
        function.expand(),
        cas.Function("CL", [x := cas.SX.sym("x")], [function(x)]),
    ]
    for copy in copies:
        assert float(copy(3)) == pytest.approx(float(function(3)), rel=1e-12)
