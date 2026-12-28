"""Tests of NeuralFoil as one block in optimizations, against the graph that NeuralFoil itself builds."""

from concurrent.futures import ThreadPoolExecutor

import casadi as cas
import neuralfoil
import numpy as np
import pytest

import aerosandbox as asb
from aerosandbox.geometry.airfoil import _neuralfoil_block, kulfan_airfoil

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


def just_beyond_the_limits(opti, x):
    """Within 0.01 beyond a limit, in NeuralFoil's scaled units, a cubic joins the limit to the valid values."""
    return beyond_the_limits(opti, x)


def transition_near_the_ends(opti, x):
    """Within 0.01 of 0 and of 1, a cubic joins the transitions to their limits: here, 0.008, 1e-5 and 0.9993."""
    return asb.KulfanAirfoil("naca2412").get_aero_from_neuralfoil(
        alpha_deg=np.array([3.0, 4.0, 5.2]),
        Re=1e6,
        n_crit=x[0],
        xtr_upper=x[1],
        xtr_lower=x[2],
        model_size="xsmall",
        include_360_deg_effects=False,
    )


def crossing_sides(opti, x):
    """The confidence is lower for an airfoil whose sides cross."""
    airfoil = asb.KulfanAirfoil(
        upper_weights=x[:8],
        lower_weights=x[8:16],
        leading_edge_weight=x[16],
        TE_thickness=x[17],
    )
    return airfoil.get_aero_from_neuralfoil(
        alpha_deg=x[18], Re=1e6, model_size="xsmall"
    )


def sides_starting_to_cross(opti, x):
    """Where the confidence falls with the crossing."""
    return crossing_sides(opti, x)


def sides_just_crossing(opti, x):
    """Where the crossing starts to count, smoothly."""
    return crossing_sides(opti, x)


def crossing_and_not_in_one_block(opti, x):
    """Two airfoils in one block, of which only the second one's sides cross, as in `sides_starting_to_cross`."""
    inputs = [cas.vertcat(x[i], x[18 + i]) for i in range(18)]
    inputs += [4.0, 1e6, 9.0, 1.0, 1.0, *[0.0] * 9]
    if kulfan_airfoil.is_in_optimization(inputs):
        return _neuralfoil_block.evaluate_neuralfoil_fast(inputs, "xsmall")
    aero = kulfan_airfoil._evaluate_neuralfoil(inputs, "xsmall")
    return {key: aero[key] for key in _neuralfoil_block.OUTPUTS}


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


def derivatives_at_a_crossing(opti, x):
    """
    The same, for the confidence of an airfoil whose sides cross, as in `sides_starting_to_cross`, by the angle of attack
    and the trailing-edge thickness, which changes the crossing.
    """
    airfoil = asb.KulfanAirfoil(
        upper_weights=CROSSING_KULFAN[:8] + 0.11,
        lower_weights=CROSSING_KULFAN[8:16],
        leading_edge_weight=CROSSING_KULFAN[16],
        TE_thickness=x[1],
    )
    confidence = airfoil.get_aero_from_neuralfoil(
        alpha_deg=x[0], Re=1e6, model_size="xsmall"
    )["analysis_confidence"]
    return {
        "forward": cas.jtimes(confidence, x, np.array([0.0, 1.0])),
        "reverse": cas.gradient(confidence, x),
    }


def shape_derivatives_at_a_crossing(opti, x):
    """And by all inputs of the shape, more than `_neuralfoil_block._MAX_ACTIVE_FOR_TENSORS`."""
    confidence = crossing_sides(opti, x)["analysis_confidence"]
    return {"forward": cas.jtimes(confidence, x, np.eye(19)[4])}


rng = np.random.default_rng(0)
naca2412 = asb.KulfanAirfoil("naca2412")
# From NeuralFoil's tests: the lower side lies above the upper one from x/c 0.5 to 0.85, by up to 2.8% of the chord. This
# is the wing airfoil of Feather's 2026 design at its commit 5870a07, rounded. NeuralFoil 0.4.8's crossing factor is 0.023.
CROSSING_KULFAN = np.array(
    [
        *(0.1518, 0.3294, -0.2472, 0.4964, -0.2469, 0.2826, -0.1394, 0.4847),
        *(-0.0271, 0.2600, -0.3761, 0.4851, -0.2461, 0.3181, 0.4988, -0.1359),
        *(-0.3709, 0.00087),
    ]
)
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
    just_beyond_the_limits: np.array([-0.0001, 3.0, -0.02, -0.005, 1.005]),
    transition_near_the_ends: np.array([7.0, 0.005, 0.995]),
    crossing_sides: np.r_[CROSSING_KULFAN, 4.0],
    # The upper side higher by 0.11 times the class function: a crossing by 0.24% of the chord at NeuralFoil's points, and
    # a factor of 0.984
    sides_starting_to_cross: np.r_[CROSSING_KULFAN + 0.11 * (np.arange(18) < 8), 4.0],
    # And by 0.115: by 0.13%, just beyond NeuralFoil's tolerance of 0.1%, and a factor of 0.99998
    sides_just_crossing: np.r_[CROSSING_KULFAN + 0.115 * (np.arange(18) < 8), 4.0],
    crossing_and_not_in_one_block: np.r_[
        naca2412.upper_weights,
        naca2412.lower_weights,
        naca2412.leading_edge_weight,
        naca2412.TE_thickness,
        CROSSING_KULFAN + 0.11 * (np.arange(18) < 8),
    ],
    shape_and_flap: np.concatenate(
        [
            naca2412.lower_weights + rng.normal(0, 0.02, 8),
            naca2412.upper_weights + rng.normal(0, 0.02, 8),
            [0.1, 0.002, 8.0, 0.7],
        ]
    ),
    airplane: np.array([50.0, 3.0, 0.5, 5.0]),
    derivatives_in_the_model: np.array([3.0, 0.5]),
    derivatives_at_a_crossing: np.array([4.0, CROSSING_KULFAN[17]]),
    shape_derivatives_at_a_crossing: np.r_[CROSSING_KULFAN + 0.11 * (np.arange(18) < 8), 4.0],
    blended_airfoils: np.array([3.0, 0.8, 0.5]),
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
        from neuralfoil import _casadi_block
    except ImportError:  # Versions without a block build the graph
        return
    monkeypatch.setattr(_casadi_block, "is_in_optimization", lambda inputs: False)


def compare(monkeypatch, model, x_value):
    """Compare the block with the graph of NeuralFoil, and return the values, Jacobian and Hessian."""
    results, function = differentiate(model, x_value)
    monkeypatch.setattr(kulfan_airfoil, "is_in_optimization", lambda inputs: False)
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


def test_deep_crossing_keeps_a_slope():
    """
    The confidence of an airfoil whose sides cross by 2.8% of the chord is small, but not 0, and it rises as the upper side
    rises, so that a floor on it has a slope toward shapes that don't cross.
    """
    opti = cas.Opti()
    x = opti.variable(18)
    confidence = crossing_sides(opti, cas.vertcat(x, 4.0))["analysis_confidence"]
    assert _neuralfoil_block.is_in_graph(confidence)
    f = cas.Function("f", [x], [confidence, cas.gradient(confidence, x)])
    value, gradient = (np.array(y).ravel() for y in f(CROSSING_KULFAN))
    # At most the factor of the deepest crossing alone, by 2.79% of the chord at NeuralFoil's points, as the confidence
    # without the factor is at most 1
    core = neuralfoil._core
    u = 0.0279 - core.CROSSING_TOLERANCE
    largest = 1 / (1 + u**2 * np.exp(-core.CROSSING_ONSET / u) / core.CROSSING_SCALE**2)
    assert 0 < value[0] < largest
    assert np.all(gradient[:8] > 0)


def test_far_beyond_a_limit():
    """An input far beyond a limit, such as a transition forced at 1e17, gives the results at the limit, with all digits."""
    airfoil = asb.KulfanAirfoil("naca2412")
    opti = cas.Opti()
    alpha = opti.variable()
    for xtr_upper in [1.5, 1e17]:
        kwargs = dict(Re=1e6, xtr_upper=xtr_upper, model_size="xsmall")
        aero = airfoil.get_aero_from_neuralfoil(alpha_deg=alpha, **kwargs)
        function = cas.Function("f", [alpha], [aero["CL"], aero["Top_Xtr"]])
        expected = airfoil.get_aero_from_neuralfoil(alpha_deg=3.0, **kwargs)
        assert [float(v) for v in function(3.0)] == pytest.approx(
            [float(expected["CL"]), float(expected["Top_Xtr"])], rel=1e-12
        )


def test_blends_are_one_input(monkeypatch):
    """The 18 Kulfan parameters of blended airfoils depend on one fraction each, which is the only input for them."""
    get_block, actives = _neuralfoil_block._get_block, []

    def record(*args):
        actives.append(args[-2])
        return get_block(*args)

    monkeypatch.setattr(_neuralfoil_block, "_get_block", record)
    differentiate(blended_airfoils, CASES[blended_airfoils])
    assert actives and all(32 in active and min(active) >= 18 for active in actives)


def test_nan(monkeypatch):
    """The optimizer may try bad inputs, such as NaN and Reynolds numbers of zero or less. Other points stay good."""
    x_value = np.array([np.nan, 3, 3, 3, 1, -1, 0, 1, 0.3, 0.3, 0.3, 0.3])
    values, _, _ = compare(monkeypatch, operating_points, x_value)
    is_good = np.isfinite(values.reshape(len(FORCES), 4))
    np.testing.assert_array_equal(is_good[1], [False, False, False, True])


# Kulfan weights of about 900, where CD overflows to inf, at an angle of attack of 30 degrees
OVERFLOWING_WEIGHTS = 3 * np.array([-6.6, -300, -247, -221, -213, -217, -225, -220])


def overflowing_aero(x, Re=2e5):
    airfoil = asb.KulfanAirfoil(
        lower_weights=x[:8], upper_weights=x[8:16], leading_edge_weight=x[16]
    )
    return airfoil.get_aero_from_neuralfoil(
        alpha_deg=x[17], Re=Re, model_size="xsmall", include_360_deg_effects=False
    )


@pytest.mark.parametrize("sides", [1, -1], ids=["apart", "crossing"])
def test_output_that_overflows(monkeypatch, sides):
    """
    An optimizer may try an airfoil with Kulfan weights of about 900, where CD overflows to inf, and so do its slopes, also
    one whose sides cross. Then the values and derivatives of outputs that don't read CD stay finite, as in the graph of
    NeuralFoil.
    """
    x_value = np.r_[sides * OVERFLOWING_WEIGHTS, -sides * OVERFLOWING_WEIGHTS, 0, 30]

    def lift_and_confidence(opti, x):
        return {k: overflowing_aero(x)[k] for k in ("CL", "analysis_confidence")}

    with np.errstate(over="ignore"):
        assert np.isinf(overflowing_aero(x_value)["CD"])
    results = compare(monkeypatch, lift_and_confidence, x_value)
    assert all(np.all(np.isfinite(result)) for result in results)


def test_change_of_output_that_overflows(monkeypatch):
    """Along one input, the change of a CD that overflows is inf, as in the graph of NeuralFoil, and not NaN."""
    x_value = np.r_[OVERFLOWING_WEIGHTS, -OVERFLOWING_WEIGHTS, 0, 30]
    along_alpha = np.eye(18)[17]

    def change(opti, x):
        return {"CD": cas.jtimes(overflowing_aero(x)["CD"], x, along_alpha)}

    opti = cas.Opti()
    x = opti.variable(18)
    expression = change(opti, x)["CD"]
    assert _neuralfoil_block.is_in_graph(expression)
    result = float(cas.Function("f", [x], [expression])(x_value))
    monkeypatch.setattr(kulfan_airfoil, "is_in_optimization", lambda inputs: False)
    use_graph_of_neuralfoil(monkeypatch)
    expected = float(cas.Function("f", [x], [change(opti, x)["CD"]])(x_value))
    assert np.isinf(expected) and result == expected


@pytest.mark.xfail(strict=True, raises=AssertionError)
def test_derivative_in_the_model_where_an_output_overflows(monkeypatch):
    """
    A model that contains a derivative, such as dCL/dalpha, where CD overflows: its Hessian is NaN, unlike that of the graph
    of NeuralFoil. Its third derivatives come from CasADi's graphs: the products of `_Tensor`, or NeuralFoil's own graph
    above `_MAX_ACTIVE_FOR_TENSORS` active inputs, where a sensitivity of 0 times the inf of CD gives NaN. NeuralFoil's
    own block does the same.
    """
    weights = np.r_[OVERFLOWING_WEIGHTS, -OVERFLOWING_WEIGHTS, 0]

    def lift_slope(opti, x):
        CL = overflowing_aero(np.r_[weights, x[0]], Re=2e5 * x[1])["CL"]
        return {"CL_alpha": cas.gradient(CL, x)[0]}

    results = compare(monkeypatch, lift_slope, np.array([30.0, 1.0]))
    assert all(np.all(np.isfinite(result)) for result in results)


def test_many_points(monkeypatch):
    """Many points go into several blocks, and their Hessians also work after the memory for them was freed."""
    model, x_value = operating_points, CASES[operating_points]
    monkeypatch.setattr(_neuralfoil_block, "N_POINTS", 5)
    expected = compare(monkeypatch, model, x_value)
    runs = _neuralfoil_block.newest_runs.results
    runs.clear()
    monkeypatch.setattr(_neuralfoil_block, "N_POINTS", 5)
    _, function = differentiate(model, x_value)
    assert [n for _, n, *_ in runs] == [5, 5, 2]
    runs.update({key: (outputs, None) for key, (outputs, _) in runs.items()})
    for result, expected_result in zip(function(x_value), expected):
        np.testing.assert_array_equal(result, expected_result)


def make_problem():
    opti = asb.Opti()
    alpha = opti.variable(init_guess=3, lower_bound=-5, upper_bound=12)
    chord = opti.variable(init_guess=1, lower_bound=0.1)
    Re = opti.parameter(1e6)
    aero = asb.Airfoil("naca2412").get_aero_from_neuralfoil(
        alpha_deg=alpha, Re=Re * chord, model_size="xsmall"
    )
    aero["Re"] = Re * chord
    opti.minimize(aero["CD"] / aero["CL"] + 0.01 * chord + 0.001 / chord)
    return opti, alpha, Re, aero


def test_optimization(monkeypatch):
    """All ways to solve a problem give the same optimum."""
    monkeypatch.setattr(kulfan_airfoil, "is_in_optimization", lambda inputs: False)
    opti, alpha, _, aero = make_problem()
    sol = opti.solve(verbose=False)
    alpha_opt, CM_opt = sol(alpha), sol(aero["CM"])
    monkeypatch.undo()

    opti, alpha, Re, aero = make_problem()
    assert _neuralfoil_block.is_in_graph(opti.f)
    for options in ({}, {"expand": True}, {"jit": True}):
        sol = opti.solve(verbose=False, **options)
        assert sol(alpha) == pytest.approx(alpha_opt, rel=1e-7)
        assert sol(aero["CM"]) == pytest.approx(CM_opt, rel=1e-7)
    assert opti.check()["problems"] == []
    sweep = opti.solve_sweep({Re: np.array([5e5, 1e6])}, verbose=False)
    assert sweep[1](alpha) == pytest.approx(alpha_opt, rel=1e-7)
    for sol in opti.solve_multistart(n_starts=2, verbose=False):
        assert sol(alpha) == pytest.approx(alpha_opt, rel=1e-6)


@pytest.mark.parametrize("change", ["other results", "missing part"])
def test_later_version_of_neuralfoil(monkeypatch, change):
    """If the block does not fit NeuralFoil, optimizations use the graph, and agree with the analysis."""
    if change == "other results":
        decode = neuralfoil._core.decode_outputs

        def decode_with_more_lift(*args, **kwargs):
            results = decode(*args, **kwargs)
            return {**results, "CL": 1.05 * results["CL"]}

        monkeypatch.setattr(neuralfoil._core, "decode_outputs", decode_with_more_lift)
    else:

        def fail(model_size):
            raise ImportError("cannot import name '_load_model'")

        monkeypatch.setattr(_neuralfoil_block, "_load_matrices", fail)
    use_graph_of_neuralfoil(monkeypatch)
    _neuralfoil_block.agrees_with_neuralfoil.cache_clear()
    try:
        opti, alpha, _, aero = make_problem()
        assert not _neuralfoil_block.is_in_graph(opti.f)
        sol = opti.solve(verbose=False)
        analysis = asb.Airfoil("naca2412").get_aero_from_neuralfoil(
            alpha_deg=sol(alpha), Re=sol(aero["Re"]), model_size="xsmall"
        )
        assert sol(aero["CL"]) == pytest.approx(analysis["CL"], rel=1e-9)
    finally:
        _neuralfoil_block.agrees_with_neuralfoil.cache_clear()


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
        assert len(_neuralfoil_block.newest_runs.results) == 0
        sol(aero["CL"])
        if i == 0:
            n_blocks = len(_neuralfoil_block._blocks)
    assert len(_neuralfoil_block._blocks) == n_blocks
    assert len(_neuralfoil_block.newest_runs.results) == 0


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


def test_changes_along_a_direction():
    """
    The derivatives of the block along a direction V, J(X) V, have the slopes and the Hessian that the full tensors of
    derivatives give, to the third order. A run is kept for its inputs: another direction gives its own results.
    """
    nfb = _neuralfoil_block
    n, active = 5, (18, 19, 32)
    weights = np.linspace(0.1, 0.3, 8)
    inputs = [*weights, *(-0.4 * weights), 0.1, 0.005, 4, 3e5, 7, 0.4, 0.6]
    X = np.tile(np.array([*inputs, *np.linspace(-0.02, 0.05, 9), 0.3])[:, None], (1, n))
    X[18] += np.linspace(-5, 10, n)
    D = np.full((n, nfb.N_INPUTS), 0.01).tobytes()
    Y, D1, D2, D3 = nfb._tensors(X.tobytes(), n, "xsmall", active, D)
    tangent_active = active + tuple(nfb.N_COLUMNS + i for i in active)
    g = np.random.default_rng(0).normal(size=(n, nfb.N_OUTPUTS))

    def scaled(x, expected):
        return x / np.max(np.abs(expected))

    block = nfb._get_block(
        "tangent", False, 0, n, ("xsmall", "tangent"), tangent_active, D
    )
    for seed in (1, 2):
        V = np.random.default_rng(seed).normal(size=X.shape)
        Z = np.concatenate([X, V]).tobytes()
        (value, slopes, _), sweep = nfb._run(
            Z, n, ("xsmall", "tangent"), tangent_active, D
        )
        H = sweep.hessian(g)
        Va = V.T[:, list(active)]
        expected = {
            "value": (value, np.einsum("pio,pi->po", D1, Va)),
            "slopes by X": (slopes[:, :3], np.einsum("pijo,pj->pio", D2, Va)),
            "slopes by V": (slopes[:, 3:], D1),
            "Hessian by X": (H[:, :3, :3], np.einsum("pijko,pk,po->pij", D3, Va, g)),
            "Hessian by X and V": (H[:, :3, 3:], np.einsum("pijo,po->pij", D2, g)),
            "Hessian by V": (H[:, 3:, 3:], 0 * H[:, 3:, 3:]),
        }
        for key, (result, value_expected) in expected.items():
            np.testing.assert_allclose(
                scaled(result, value_expected + 1e-300),
                scaled(value_expected, value_expected + 1e-300),
                rtol=0,
                atol=1e-12,
                err_msg=key,
            )
        # The block, with its kept runs, gives the result of this direction
        from_block = np.array(block(np.concatenate([X, V]).T))
        np.testing.assert_allclose(from_block, value, rtol=1e-14, atol=1e-14)
