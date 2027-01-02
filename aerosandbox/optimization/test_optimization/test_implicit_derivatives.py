"""
The solution of an `Opti` problem has derivatives by the tensors of PyTorch and the arrays of JAX in it.

So do the results of all analyses that contain a solver, see also `test_pytorch.py`.
"""

import gc
import math
import warnings
import weakref
from typing import Any, Callable

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.numpy import _unsolved
from aerosandbox.numpy._dispatch import jacobian_of
from aerosandbox.numpy._unsolved import NoValueYet
from aerosandbox.structures.tube_spar_bending import TubeSparBendingStructure

P = [1.3, 2.1, 0.7]


def solve_equations(p):
    opti = asb.Opti()
    x = opti.variable(init_guess=[2.4, 2.0])
    y = opti.variable(init_guess=2.3, log_transform=True)
    opti.subject_to(
        [x**2 * p[0] == np.array([p[1], 3.0]) * y, y * np.exp(p[2]) == x[0] + x[1]]
    )
    sol = opti.solve(verbose=False)
    return sol(y * p[0] + x[1])


def optimize(p):
    """An optimum where a bound, both sides of a constraint, and an equation are active, and other constraints are not."""
    opti = asb.Opti()
    x = opti.variable(init_guess=[[1.0, 2.0, 1.0], [1.0, 1.0, 0.1]], upper=p[2])
    y = opti.variable(init_guess=1)
    q = opti.parameter(0.3)
    product = x @ np.stack([p, 1 / np.array(p)], axis=1)
    opti.subject_to(
        [
            x[0, 0] + y >= p[0],
            x[0] - x[1] <= 100,
            opti.bounded(-p[2] / 20, x[1, 1:], q * p[0]),
            product[1, 1] == p[1] * q,
        ]
    )
    goal = np.array([[p[1], 3, 0.2], [0.1, 5, -5]])
    opti.maximize(-np.sum((x - goal) ** 2 * p[0]) - y**4 - x[0, 0] * y * p[1])
    sol = opti.solve(verbose=False, tolerance=1e-12)
    return np.sum(sol(product) ** 2) + sol(y) * p[1]


def bend_spar(p):
    return TubeSparBendingStructure(
        length=p[0] * 10,
        diameter_function=0.1,
        wall_thickness_function=lambda y: 1e-3 * p[1] * (1.2 - y / 10 / p[0]),
        force_per_length=30 * p[2],
        n_points=10,
    ).u[-1]


def integrate(p, method="LSODA"):
    """A stiff oscillator, with a start and a duration that are inputs, too."""

    def get_rates(t, y):
        return np.stack([y[1], 20 * p[0] * (1 - y[0] ** 2) * y[1] - y[0] * np.cos(t)])

    options: dict[str, Any] = dict(method=method, rtol=1e-9, atol=1e-9)
    y0 = np.stack([p[1], 0 * p[1]])
    return np.solve_ivp(get_rates, (0.1 * p[1], 2 + p[2]), y0, **options).y[0, -1]


FUNCTIONS = [solve_equations, optimize, bend_spar, integrate]


@pytest.mark.parametrize("function", FUNCTIONS)
def test_pytorch(function):
    torch = pytest.importorskip("torch")
    p = torch.tensor(P, dtype=torch.float64, requires_grad=True)
    assert function(p).item() == pytest.approx(function(P), rel=1e-12)
    assert torch.autograd.gradcheck(function, p, eps=1e-4, atol=1e-5, rtol=1e-5)
    assert torch.autograd.gradgradcheck(function, p, eps=1e-4, atol=1e-4, rtol=1e-4)
    if function is optimize:  # `torch.func` takes another way
        hessian = torch.autograd.functional.hessian(function, p)
        assert torch.allclose(torch.func.hessian(function)(p), hessian)
    if function is integrate:  # Its steps depend on the values
        return

    ### `torch.vmap()` solves for each case, as a loop, also in a batch of batches
    points = p.detach() * torch.tensor([[1.0], [0.98], [1.03]], dtype=torch.float64)
    expected = torch.stack([torch.func.grad(function)(point) for point in points])
    assert torch.allclose(torch.vmap(torch.func.grad(function))(points), expected, rtol=1e-9, atol=1e-12)
    if function is solve_equations:
        nested = torch.vmap(torch.vmap(torch.func.grad(function)))(torch.stack([points, points.flip(0)]))
        assert torch.allclose(nested, torch.stack([expected, expected.flip(0)]), rtol=1e-9, atol=1e-12)
    if function is optimize:  # Forward mode over the sparse solves of each case, with active limits, against reverse mode
        loop = torch.stack([torch.func.jacrev(torch.func.jacrev(function))(point) for point in points])
        for transform in (torch.func.hessian, lambda f: torch.func.jacfwd(torch.func.jacfwd(f))):
            assert torch.allclose(torch.vmap(transform(function))(points), loop, rtol=1e-8, atol=1e-10)
            assert torch.allclose(transform(function)(points[0]), loop[0], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("method", ["RK23", "RK45", "DOP853", "Radau", "BDF"])
def test_integrators(method):
    torch = pytest.importorskip("torch")
    p = torch.tensor(P, dtype=torch.float64, requires_grad=True)
    gradients = [
        torch.autograd.grad(integrate(p, m), p)[0].numpy() for m in (method, "LSODA")
    ]
    assert gradients[0] == pytest.approx(gradients[1], rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("function", FUNCTIONS)
def test_jax(function, jax_with_double_precision):
    jax = jax_with_double_precision
    p = jax.numpy.array(P)
    gradient = jax.grad(function)(p)
    for i, step in enumerate(1e-4 * onp.eye(3)):
        slope = (function(P + step) - function(P - step)) / 2e-4
        assert gradient[i] == pytest.approx(slope, rel=1e-5, abs=1e-6)
    if function is integrate:  # Its steps depend on the values
        return

    ### The solver runs when the compiled function runs, once for each point
    points = p * jax.numpy.array([[1.0], [0.98], [1.03]])
    gradients = jax.jit(jax.vmap(jax.grad(function)))(points)
    for point, gradient in zip(points, gradients):
        expected = onp.asarray(jax.grad(function)(point))
        assert gradient == pytest.approx(expected, rel=1e-6, abs=1e-8)


def test_long_trajectory():
    """The Jacobian of its 3,500 equations is sparse. As a dense matrix, it would need seconds and 100 MB."""
    torch = pytest.importorskip("torch")

    def move_cart(p):
        """Move a cart by p[1] with the least energy, with drag and a limit on the force."""
        opti = asb.Opti()
        time = np.linspace(0, 1, 500)
        x = opti.variable(init_guess=1.1 * time)
        v = opti.derivative_of(x, time, derivative_init_guess=1)
        force = opti.variable(init_guess=0, shape=500, lower=-p[2], upper=p[2])  # fmt: skip
        opti.constrain_derivative(force - p[0] * v**2, v, time)
        opti.subject_to([x[0] == 0, x[-1] == p[1], v[0] == 0, v[-1] == 0])
        opti.minimize(np.trapezoid(force**2, time))
        sol = opti.solve(verbose=False, tolerance=1e-10)
        return sol(np.trapezoid(force**2 * x, time))

    p0 = onp.array([0.5, 1.0, 5.0])
    p = torch.tensor(p0, requires_grad=True)
    (gradient,) = torch.autograd.grad(move_cart(p), p)
    for i, step in enumerate(1e-3 * onp.eye(3)):
        slope = (move_cart(p0 + step) - move_cart(p0 - step)) / 2e-3
        assert gradient[i].item() == pytest.approx(slope, rel=1e-3)


def test_ode_in_a_problem():
    """Find the start from which an ODE ends at a given point: y = 1 / (1 / start + p[0] * t)."""
    torch = pytest.importorskip("torch")
    p = torch.tensor(P, dtype=torch.float64, requires_grad=True)
    opti = asb.Opti()
    start = opti.variable(init_guess=0.5)
    options: dict[str, Any] = {"t_eval": [0, 1.5], "rtol": 1e-10, "atol": 1e-10}
    y = np.solve_ivp(lambda t, y: -p[0] * y**2, (0, 1.5), np.stack([start]), **options)
    opti.subject_to(y.y[0, -1] == p[2] / 2)
    result = opti.solve(verbose=False)(start)
    expected = 1 / (2 / p[2] - p[0] * 1.5)
    assert result.item() == pytest.approx(expected.item(), rel=1e-5)
    gradients = [torch.autograd.grad(i, p)[0].numpy() for i in (result, expected)]
    assert gradients[0] == pytest.approx(gradients[1], rel=1e-4)


@pytest.mark.parametrize("unit", [1e-3, 1, 250e6])
def test_limit_in_any_unit(unit):
    """The thinnest rod that carries a force: its diameter is (force / strength) ** 0.5. A gradient was zero for pascals."""
    torch = pytest.importorskip("torch")
    force = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    opti = asb.Opti()
    diameter = opti.variable(init_guess=2, lower=0.5)
    slack = opti.variable(init_guess=1, upper=2)
    dual = opti.subject_to(unit * force / diameter**2 <= unit)
    # The same limit twice has the same derivative
    opti.subject_to([unit * force / diameter**2 <= unit, unit * slack <= 3 * unit])
    opti.minimize(diameter + (slack - force / 2) ** 2)
    sol = opti.solve(verbose=False)
    size = sol(diameter)
    gradients = [
        torch.autograd.grad(sol(x), force, retain_graph=True)[0]
        for x in (diameter, slack)
    ]
    assert gradients[0].item() == pytest.approx(size.item() / 4, rel=1e-4)
    assert gradients[1].item() == pytest.approx(0.5, rel=1e-4)
    assert 2 * sol(dual).item() == pytest.approx(size.item() / 2 / unit, rel=1e-3)


def test_tensors_that_change():
    """`solve()` reads their values, as a training loop needs it. Then, the solution keeps these."""
    torch = pytest.importorskip("torch")
    p = torch.tensor(3.0, requires_grad=True)  # In single precision
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    opti.minimize((x - p) ** 2)
    old = opti.solve(verbose=False)
    with torch.no_grad():
        assert float(old(x)) == pytest.approx(3)
        p += 1
        without_derivatives = opti.solve(verbose=False)
    new = opti.solve(verbose=False)
    for sol, value in [(old, 3), (new, 4)]:
        result = sol(x * p)
        assert result.item() == pytest.approx(value**2)
        assert torch.autograd.grad(result, p)[0].item() == pytest.approx(2 * value)
    assert not without_derivatives(x).requires_grad


def test_initial_guess_that_is_traced():
    """It decides which one of two optima the solver finds, also for each case of a batch."""
    jax, torch = pytest.importorskip("jax"), pytest.importorskip("torch")

    def solve(guess):
        opti = asb.Opti()
        x = opti.variable(init_guess=guess)
        opti.minimize((x**2 - 1) ** 2 + 0.1 * x)
        return opti.solve(verbose=False)(x)

    assert solve(0.8) == pytest.approx(0.987, abs=1e-3)
    guesses = jax.numpy.array([0.8, -0.8])
    results = jax.jit(jax.vmap(solve))(guesses)
    assert results == pytest.approx(onp.array([0.987, -1.012]), abs=1e-3)
    loop = [solve(0.8), solve(-0.8)]
    assert torch.vmap(solve)(torch.tensor([0.8, -0.8], dtype=torch.float64)).numpy() == pytest.approx(loop, rel=1e-12)


def test_opti_value_where_jax_traces():
    """Inside `jax.jit()`, the solver has no values yet, so `opti.value()` says to use `sol(x)`; afterwards, it has them."""
    jax = pytest.importorskip("jax")
    found = []

    def solve(guess):
        opti = asb.Opti()
        x = opti.variable(init_guess=guess)
        opti.minimize((x**2 - 1) ** 2 + 0.1 * x)
        found.append((opti, x))
        with pytest.raises(NoValueYet, match=r"use `sol\(x\)`"):
            opti.value(x)  # Before the solve
        sol = opti.solve(verbose=False)
        with pytest.raises(NoValueYet, match=r"use `sol\(x\)`"):
            opti.value(x)
        return sol(x)

    assert jax.jit(solve)(jax.numpy.array(0.8)) == pytest.approx(0.987, abs=1e-3)
    [(opti, x)] = found
    assert opti.value(x) == pytest.approx(0.987, abs=1e-3)

    # Also when JAX traces only an array in the formulas, with the initial guess a number
    def solve_for(target):
        opti = asb.Opti()
        x = opti.variable(init_guess=0)
        opti.minimize((x - target) ** 2)
        found.append((opti, x))
        sol = opti.solve(verbose=False)
        with pytest.raises(NoValueYet, match=r"use `sol\(x\)`"):
            opti.value(x)
        return sol(x)

    assert jax.jit(solve_for)(jax.numpy.array(3.0)) == pytest.approx(3)
    opti, x = found[-1]
    assert opti.value(x) == pytest.approx(3)


def test_integers_and_a_bound_of_zero():
    """An array of integers gives floats. The logarithm of a bound of zero must not make derivatives NaN."""
    jax = pytest.importorskip("jax")

    def solve(p):
        opti = asb.Opti()
        bounds = np.stack([0 * p, p])
        x = opti.variable(init_guess=[1, 5], log_transform=True, lower=bounds)
        opti.minimize(np.sum((x - 0.5) ** 2))
        return np.sum(opti.solve(verbose=False)(x))

    assert solve(jax.numpy.array(3)) == pytest.approx(3.5, rel=1e-5)
    assert jax.grad(solve)(3.0) == pytest.approx(1, rel=1e-4)


def test_parameters_are_numbers():
    torch = pytest.importorskip("torch")
    opti = asb.Opti()
    p = opti.parameter(1)
    for set_parameter in (
        opti.parameter,
        lambda value: opti.set_value(p, value),
        lambda value: opti.variable(init_guess=value, freeze=True),
    ):
        with pytest.raises(TypeError, match="Use the tensor itself"):
            set_parameter(torch.tensor(2.0))


def test_solutions_without_derivatives():
    """They have values. The error comes if somebody asks for derivatives."""
    torch = pytest.importorskip("torch")
    p = torch.tensor(1.0, requires_grad=True)
    cases: list[tuple[Callable, dict[str, Any], str]] = [
        (lambda x: x[0] == p, {}, "no unique derivatives"),
        (
            lambda x: x**2 == p + 3,
            {"max_iter": 1, "on_failure": "last"},
            "the solver failed",
        ),
    ]
    for equations, options, message in cases:
        opti = asb.Opti()
        x = opti.variable(init_guess=[1, 5])
        opti.subject_to(equations(x))
        with warnings.catch_warnings(action="ignore"):
            result = opti.solve(verbose=False, **options)(x)
        assert result.isfinite().all()
        with pytest.raises(ValueError, match=message):
            torch.autograd.grad(result[0], p)


def test_analysis_joins_the_problem_of_its_inputs():
    opti = asb.Opti()
    length = opti.variable(init_guess=5)
    spar = TubeSparBendingStructure(
        length=length,
        diameter_function=0.1,
        wall_thickness_function=1e-3,
        force_per_length=30,
    )
    opti.subject_to(spar.u[-1] == 0.1)
    sol = opti.solve(verbose=False)
    assert spar.opti is opti
    assert bend_spar_of_length(sol(length)) == pytest.approx(0.1, rel=1e-6)


def bend_spar_of_length(length):
    return TubeSparBendingStructure(
        length=length,
        diameter_function=0.1,
        wall_thickness_function=1e-3,
        force_per_length=30,
    ).u[-1]


##### `np.gradient_of()` through every analysis that solves equations inside


def make_wing(span=2.0, **control_surface) -> asb.Wing:
    surfaces = [asb.ControlSurface(**control_surface)] if control_surface else []
    return asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=0.3, airfoil=asb.Airfoil("naca2412"), control_surfaces=surfaces),
            asb.WingXSec(xyz_le=[0.02, span / 2, 0], chord=0.2, airfoil=asb.Airfoil("naca2412")),
        ],
    )


def lift_of_nonlinear_lifting_line(alpha):
    airplane = asb.Airplane(wings=[make_wing()])
    op_point = asb.OperatingPoint(velocity=15, alpha_deg=alpha)
    return asb.NonlinearLiftingLine(airplane, op_point, spanwise_resolution=2, model_size="xsmall").run()["CL"]


def lift_of_lifting_line(mach):
    airplane = asb.Airplane(wings=[make_wing()])
    op_point = asb.OperatingPoint(velocity=340 * mach, alpha_deg=4)
    return asb.LiftingLine(airplane, op_point, spanwise_resolution=2, model_size="xsmall").run()["CL"]


def lift_slope_of_nonlinear_lifting_line(alpha):
    airplane = asb.Airplane(wings=[make_wing()])
    analysis = asb.NonlinearLiftingLine(
        airplane, asb.OperatingPoint(velocity=15, alpha_deg=alpha), spanwise_resolution=2, model_size="xsmall"
    )
    return analysis.run_with_stability_derivatives(alpha=True, beta=False, p=False, q=False, r=False)["CLa"]


def trimmed_angle_of_attack(velocity):
    tail = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[0.9, 0, 0.1],
                chord=0.15,
                airfoil=asb.Airfoil("naca0010"),
                control_surfaces=[asb.ControlSurface(name="Elevator")],
            ),
            asb.WingXSec(xyz_le=[0.93, 0.3, 0.1], chord=0.1, airfoil=asb.Airfoil("naca0010")),
        ],
    )
    trim = asb.Trim(
        asb.Airplane(wings=[make_wing(), tail]),
        asb.OperatingPoint(velocity=velocity),
        asb.MassProperties(mass=1.0, x_cg=0.15),
        ["Elevator"],
    )
    return trim.op_point.alpha_deg


def heave_of_aeroelastic_wing(velocity):
    wing = asb.Wing(
        symmetric=True,
        xsecs=[asb.WingXSec(xyz_le=[-0.03, y, 0], chord=0.1, airfoil=asb.Airfoil("naca0018")) for y in (0, 0.5)],
    )
    aero = asb.AeroelasticAnalysis(
        airplane=asb.Airplane(wings=[wing]),
        op_point=asb.OperatingPoint(velocity=velocity, alpha_deg=5),
        EI=4.0,
        GJ=3.0,
        EI_chordwise=3300,
        axis_x_over_c=0.3,
        g=0,
        chordwise_resolution=2,
    )
    return aero.run()["heave"][-1]


def thrust_of_propeller(rpm):
    propeller = asb.Propeller(
        n_blades=2,
        xsecs=[
            asb.PropellerXSec(radius=r, chord=0.03, twist_deg=2 / r, airfoil=asb.Airfoil("naca4412"))
            for r in onp.linspace(0.02, 0.15, 4)
        ],
    )
    return asb.BladeElementMomentum(propeller, asb.OperatingPoint(velocity=5), rpm=rpm, model_size="xsmall").run()[
        "thrust"
    ]


def rpm_of_motor_and_propeller(throttle=None, thrust=None):
    from aerosandbox.library.propulsion_electric import motor_propeller_battery_performance

    propeller = asb.Propeller(
        n_blades=2,
        xsecs=[
            asb.PropellerXSec(radius=r, chord=0.03, twist_deg=2 / r, airfoil=asb.Airfoil("naca4412"))
            for r in onp.linspace(0.02, 0.15, 4)
        ],
    )
    return motor_propeller_battery_performance(
        propeller, asb.OperatingPoint(velocity=5), battery_voltage=11.1, kv=920, resistance=0.12, no_load_current=0.5,
        throttle=throttle, thrust=thrust,
    )["rpm"]  # fmt: skip


def lift_of_airfoil(alpha):
    return asb.AirfoilInviscid(
        airfoil=asb.Airfoil("naca4408").repanel(30), op_point=asb.OperatingPoint(velocity=1, alpha_deg=alpha)
    ).CL


def fitted_slope(scale):
    x = onp.linspace(0, 1, 20)
    y = np.asarray(scale) * np.sin(x) + x
    return asb.FittedModel(lambda x, p: p["a"] * x + p["b"] * x**2, x, y, {"a": 1.0, "b": 0.0}, verbose=False).parameters["a"]


class _Root(asb.ImplicitAnalysis):
    """An analysis of a user's, which only declares its equations."""

    @asb.ImplicitAnalysis.initialize
    def __init__(self, p, *, opti=None):
        self.a = self.opti.variable(init_guess=1)
        self.b = self.opti.variable(init_guess=2)
        self.opti.subject_to([self.a == self.b**2, self.b * self.a == p])


SOLVERS = {
    "NonlinearLiftingLine": (lift_of_nonlinear_lifting_line, 4.0, 1e-3),
    "LiftingLine": (lift_of_lifting_line, 0.1, 1e-4),
    "its stability derivatives": (lift_slope_of_nonlinear_lifting_line, 4.0, 1e-3),
    "Trim": (trimmed_angle_of_attack, 15.0, 1e-3),
    "AeroelasticAnalysis": (heave_of_aeroelastic_wing, 20.0, 1e-3),
    "BladeElementMomentum": (thrust_of_propeller, 4000.0, 1.0),
    "motor_propeller_battery_performance(throttle=)": (rpm_of_motor_and_propeller, 0.7, 1e-4),
    "motor_propeller_battery_performance(thrust=)": (lambda T: rpm_of_motor_and_propeller(thrust=T), 2.0, 1e-3),
    "AirfoilInviscid": (lift_of_airfoil, 3.0, 1e-3),
    "TubeSparBendingStructure": (lambda x: bend_spar([x, 2.1, 0.7]), 1.3, 1e-4),
    "FittedModel": (fitted_slope, 2.0, 1e-3),
    "ImplicitAnalysis of a user": (lambda p: _Root(p).b, 3.0, 1e-4),
    "a function that solves an Opti": (lambda x: optimize([x, 2.1, 0.7]), 1.3, 1e-4),
}


@pytest.mark.parametrize("name", SOLVERS)
def test_gradient_of_through_a_solver(name):
    """
    `np.gradient_of()` takes the solution of the equations along, as for tensors: at numbers, giving numbers, twice, and
    of a variable of an `Opti`, which the analysis solves at each iteration. It raised an error for all of these.
    """
    f, x0, step = SOLVERS[name]
    slope = np.gradient_of(f, x0)
    assert isinstance(slope, (float, onp.ndarray)) and onp.ndim(slope) == 0  # Numbers, also through stability derivatives
    assert slope == pytest.approx((f(x0 + step) - f(x0 - step)) / (2 * step), rel=1e-5)
    # The second derivative, against differences of the exact first ones (with a garbage collection between the two, which
    # deleted the callbacks of the solves inside that formulas still called, as below)
    curvature = (np.gradient_of(f, x0 + step) - np.gradient_of(f, x0 - step)) / (2 * step)
    second = np.gradient_of(lambda x: (np.gradient_of(f, x), gc.collect())[0], x0)
    assert second == pytest.approx(curvature, rel=1e-4, abs=1e-9 * abs(slope))

    # A garbage collection between building and solving, and before `sol()`
    opti = asb.Opti()
    x = opti.variable(init_guess=1.02 * x0)
    opti.subject_to(x == x0)
    in_problem = np.gradient_of(f, x)
    gc.collect()
    sol = opti.solve(verbose=False)
    gc.collect()
    assert sol(in_problem) == pytest.approx(slope, rel=1e-6)


def as_the_solver_sees_it(g, x, points: list[float]) -> onp.ndarray:
    """
    The value of `g`, and its first and second derivatives by the variable `x` (of scale 1), as CasADi gives them to a
    solver, at each of the points: [point, order]. Inputs that stand for their values, as of stability derivatives, have them.
    """
    import casadi as cas
    from aerosandbox.optimization._casadi_engine import _inputs, to_casadi

    expression = to_casadi(g)
    [symbol] = cas.symvar(to_casadi(x))
    others = [s for s in cas.symvar(expression) if not cas.is_equal(s, symbol)]
    second, first = cas.hessian(expression, symbol)
    f = cas.Function("f", [symbol, *others], [cas.vertcat(expression, first, second)])
    values = [onp.ravel(_inputs[hash(s)].value) for s in others]
    return onp.array([onp.ravel(f(point, *values)) for point in points])


def root_of_cubic(x):
    """y with y^3 + y = x, as an analysis gives it: from a solver of numbers, with derivatives from the equation."""
    from aerosandbox.numpy._dispatch import call_later

    def solve(x):
        y = 1.0
        for _ in range(50):
            y -= (y**3 + y - x) / (3 * y**2 + 1)
        return (y,)

    [y] = call_later(solve, ((),), [x])
    return np.differentiate_root(lambda y: y**3 + y - x, y)


def derivatives_of_root_of_cubic(x: float) -> onp.ndarray:
    """y and its derivatives by x, of orders 1 to 6, from the series of y = y0 + u: (3 y0^2 + 1) u + 3 y0 u^2 + u^3 = t."""
    y0 = float(root_of_cubic(x))
    u = onp.zeros(7)
    for _ in range(7):  # Each pass makes one more coefficient exact
        u2 = onp.convolve(u, u)[:7]
        u = (onp.eye(7)[1] - 3 * y0 * u2 - onp.convolve(u2, u)[:7]) / (3 * y0**2 + 1)
    return (u + onp.eye(7)[0] * y0) * [math.factorial(k) for k in range(7)]


def test_a_root_in_an_expanded_problem():
    """`opti.solve(expand=True)` of a root gives the same optimum: in CasADi's scalar form, its Hessian is NaN."""
    opti = asb.Opti()
    x = opti.variable(init_guess=2.0)
    opti.minimize((root_of_cubic(x) - 1.2) ** 2)
    expected = opti.solve(verbose=False)(x)
    assert opti.solve(verbose=False, expand=True)(x) == pytest.approx(expected, rel=1e-6)


def test_derivatives_of_derivatives_of_a_root():
    """
    `opti.jacobian()` of a root, one, two and three deep, gives the solver exact values, first and second derivatives. An
    order was missing, without an error: of the first, the second derivative (the third of y) was -0.0234 in place of
    0.0820; of the second, the first derivative, so the optimum below moved; three deep, the value.
    """
    exact = derivatives_of_root_of_cubic(2.0)  # 1, 1/4, -3/32, 21/256, -225/2048, ...
    opti = asb.Opti()
    x = opti.variable(init_guess=2.0, scale=1)
    g = root_of_cubic(x)
    jacobians = []
    for order in (1, 2, 3):
        g = opti.jacobian(g, x)
        jacobians.append(g)
        assert as_the_solver_sees_it(g, x, [2.0])[0] == pytest.approx(exact[order : order + 3], rel=1e-12), order

    # Where y'''(x) + 2 (x - 2) = 0
    opti.minimize(jacobians[1] + (x - 2) ** 2)
    optimum = opti.solve(verbose=False)(x)
    expected = 2.0
    for _ in range(20):
        derivatives = derivatives_of_root_of_cubic(expected)
        expected -= (derivatives[3] + 2 * (expected - 2)) / (derivatives[4] + 2)
    assert optimum == pytest.approx(expected, rel=1e-9)

    # A root made inside a derivative, of a root captured from outside: G(x) = y'(x + y(x)) = 1 / (3 y(u)^2 + 1) at u =
    # x + y(x). Its second derivative was 7.8% off under `opti.jacobian()`: the inner root's own steps used the captured
    # root as it was
    def compose(c, s):  # The series of c(s(t)), for s(0) = 0
        result, power = onp.zeros(7), onp.eye(7)[0]
        for coefficient in c:
            result, power = result + coefficient * power, onp.convolve(power, s)[:7]
        return result

    factorials = onp.array([math.factorial(k) for k in range(7)])
    r = derivatives_of_root_of_cubic(2.0) / factorials
    y = compose(derivatives_of_root_of_cubic(2.0 + r[0]) / factorials, r - onp.eye(7)[0] * r[0] + onp.eye(7)[1])
    denominator, G = 3 * onp.convolve(y, y)[:7] + onp.eye(7)[0], onp.zeros(7)
    for _ in range(7):
        G = (onp.eye(7)[0] - onp.convolve(denominator - denominator[0] * onp.eye(7)[0], G)[:7]) / denominator[0]
    exact = G * factorials
    for differentiate in (np.gradient_of, jacobian_of):
        opti = asb.Opti()
        x = opti.variable(init_guess=2.0, scale=1)
        captured = root_of_cubic(x)
        g = differentiate(lambda p: root_of_cubic(p + captured), x)
        for order in (0, 1, 2):
            assert as_the_solver_sees_it(g, x, [2.0])[0] == pytest.approx(exact[order : order + 3], rel=1e-12), order
            g = opti.jacobian(g, x)


def lift_slope_of_lifting_line(mach):
    airplane = asb.Airplane(wings=[make_wing()])
    analysis = asb.LiftingLine(
        airplane, asb.OperatingPoint(velocity=340 * mach, alpha_deg=4), spanwise_resolution=2, model_size="xsmall"
    )
    return analysis.run_with_stability_derivatives(alpha=True, beta=False, p=False, q=False, r=False)["CLa"]


def slope_of(f):
    return lambda x: np.gradient_of(f, x)


IN_AN_OPTI = {
    "LiftingLine": SOLVERS["LiftingLine"],
    "its stability derivatives": (lift_slope_of_lifting_line, 0.1, 1e-4),
    # Those that join the problem of their inputs, as variables and constraints, solve apart inside `np.gradient_of()`
    "Trim": (slope_of(trimmed_angle_of_attack), 15.0, 1e-3),
    "NonlinearLiftingLine": (slope_of(lift_of_nonlinear_lifting_line), 4.0, 1e-3),
    "BladeElementMomentum": (slope_of(thrust_of_propeller), 4000.0, 1.0),
    "ImplicitAnalysis of a user": (slope_of(lambda p: _Root(p).b), 3.0, 1e-4),
    "a function that solves an Opti": (slope_of(lambda x: optimize([x, 2.1, 0.7])), 1.3, 1e-4),
}


@pytest.mark.parametrize("name", IN_AN_OPTI)
def test_derivatives_of_a_solved_result_in_an_opti(name):
    """
    `opti.jacobian()` of the result of each analysis that solves equations, in an `Opti`, gives the solver exact second
    derivatives: central differences of the exact first ones. An order was missing.
    """
    f, x0, step = IN_AN_OPTI[name]
    opti = asb.Opti()
    x = opti.variable(init_guess=x0, scale=1)
    g = opti.jacobian(f(x), x)
    (_, first, second), (_, below, _), (_, above, _) = as_the_solver_sees_it(g, x, [x0, x0 - step, x0 + step])
    assert second == pytest.approx((above - below) / (2 * step), rel=1e-4, abs=1e-6 * abs(first))


def _analyses_alive() -> int:
    """
    How many problems and analyses live, after garbage collections until one frees nothing: each level of solves within
    solves is freed one collection later: what the entries of tables with weak keys hold, such as `_unsolved.units` and
    `_unsolved.taken_of`, goes one collection after their key.
    """
    while gc.collect():
        pass
    return sum(isinstance(x, (asb.Opti, asb.OptiSol, asb.ImplicitAnalysis, asb.ExplicitAnalysis)) for x in gc.get_objects())


@pytest.mark.parametrize("name", SOLVERS)
def test_derivatives_through_a_solver_keep_nothing(name):
    """
    A result through a solver, and its derivatives, keep no problem or analysis alive once they are gone. With PyTorch,
    each kept its own for good (and 340 MB in 150 gradients), since it stored the result, whose graph held its residual;
    with `np.gradient_of()`, `Trim` did, whose step held the trim, which held the step.
    """
    f, x0, _ = SOLVERS[name]
    np.gradient_of(f, x0)  # (Whatever is made once, such as NeuralFoil's models)
    alive = _analyses_alive()
    np.gradient_of(f, x0)
    assert _analyses_alive() == alive

    torch = pytest.importorskip("torch")

    def derivatives(order):
        p = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
        y = f(p)
        for k in range(order):
            (y,) = torch.autograd.grad(y, p, create_graph=k < order - 1)

    derivatives(1)  # (Whatever is made once, such as NeuralFoil's models)
    alive = _analyses_alive()
    for order in (0, 1, 2):
        derivatives(order)
        assert _analyses_alive() == alive, order


# Second derivatives in eager JAX: of the analyses that failed, and of each kind of solve (which joins the problem of its
# inputs, or not; of a user's; an `Opti`), but not of each analysis: eager JAX compiles each operation, 10 to 40 s each
# (`test_gradient_of_through_a_solver()` checks the second derivatives of all, by numbers)
SECOND_IN_EAGER_JAX = {
    "LiftingLine", "Trim", "AirfoilInviscid", "TubeSparBendingStructure", "FittedModel", "ImplicitAnalysis of a user",
    "a function that solves an Opti",
}  # fmt: skip


@pytest.mark.parametrize("name", SOLVERS)
def test_eager_jax_through_a_solver(name, jax_with_double_precision):
    """
    Arrays of JAX with values, as outside of `jax.jit()`: the residual runs with values, and so may decide by them, as
    LiftingLine does by its Mach number. `jax.grad()` of LiftingLine and Trim, and a plain call of LiftingLine, raised
    errors (the residual was traced as in `jax.jit()`). With garbage collections between the steps, which deleted the
    callbacks of the solves inside `np.gradient_of()` where formulas still called them.
    """
    jax = jax_with_double_precision
    f, x0, _ = SOLVERS[name]
    value = f(x0)
    assert float(f(jax.numpy.asarray(x0))) == pytest.approx(value, rel=1e-9)
    result, slope = jax.value_and_grad(f)(x0)
    gc.collect()
    assert float(result) == pytest.approx(value, rel=1e-9)
    assert float(slope) == pytest.approx(np.gradient_of(f, x0), rel=1e-7)
    if name in SECOND_IN_EAGER_JAX:
        second = np.gradient_of(lambda x: (np.gradient_of(f, x), gc.collect())[0], x0)
        assert float(jax.grad(jax.grad(f))(x0)) == pytest.approx(second, rel=1e-6)


def optimum_of(p):
    """x = p^(1/3) minimizes x^4/4 - p x."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    opti.minimize(x**4 / 4 - p * x)
    return opti.solve(verbose=False)(x)


def test_third_derivatives_of_an_optimum(jax_with_double_precision):
    """
    Each order is exact, in each mode: the third was -0.0117 with PyTorch and with JAX under `jax.jit()`, without an error
    (two Newton steps give two orders), and PyTorch raised an error for a plain second derivative of two first ones.
    """
    torch = pytest.importorskip("torch")
    jax = jax_with_double_precision
    second, third = -2 / 9 * 2 ** (-5 / 3), 10 / 27 * 2 ** (-8 / 3)

    grad = jax.grad
    assert grad(grad(grad(optimum_of)))(2.0) == pytest.approx(third, rel=1e-7)
    assert jax.jit(grad(grad(grad(optimum_of))))(2.0) == pytest.approx(third, rel=1e-7)
    assert grad(grad(grad(jax.checkpoint(optimum_of))))(2.0) == pytest.approx(third, rel=1e-7)
    assert jax.jacfwd(jax.jacfwd(jax.jacfwd(optimum_of)))(2.0) == pytest.approx(third, rel=1e-7)
    assert np.gradient_of(lambda a: np.gradient_of(lambda b: np.gradient_of(optimum_of, b), a), 2.0) == pytest.approx(
        third, rel=1e-7
    )

    p = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    (first,) = torch.autograd.grad(optimum_of(p), p, create_graph=True)
    (second_by_autograd,) = torch.autograd.grad(first, p, create_graph=True, retain_graph=True)
    assert second_by_autograd.item() == pytest.approx(second, rel=1e-7)
    assert torch.autograd.grad(second_by_autograd, p, retain_graph=True)[0].item() == pytest.approx(third, rel=1e-7)
    # Two first derivatives that meet in a second one
    (first_at_twice,) = torch.autograd.grad(optimum_of(2 * p), p, create_graph=True)
    assert torch.autograd.grad(first + first_at_twice, p)[0].item() == pytest.approx(
        second + 4 * (-2 / 9 * 4 ** (-5 / 3)), rel=1e-7
    )
    func = torch.func
    p = torch.tensor(2.0, dtype=torch.float64)
    for name, d3 in {
        "grad": func.grad(func.grad(func.grad(optimum_of))),
        "jacfwd": func.jacfwd(func.jacfwd(func.jacfwd(optimum_of))),
        "jacfwd of jacrev": func.jacfwd(func.jacrev(func.jacrev(optimum_of))),
        "jacrev of jacfwd": func.jacrev(func.jacfwd(func.jacfwd(optimum_of))),
    }.items():
        assert d3(p).item() == pytest.approx(third, rel=1e-7), name


def test_the_same_outer_problem_twice():
    """
    Each outer solve starts the solves inside from their own initial guess: y^3 + y^2 / 2 - y = p has two roots near
    p = 0, and the second solve at p = 0, after one at p = -2, gave the other one.
    """

    def root(p):
        opti = asb.Opti()
        y = opti.variable(init_guess=0.8)
        opti.subject_to(y**3 + 0.5 * y**2 - y == p)
        return opti.solve(verbose=False)(y)

    opti = asb.Opti()
    p = opti.parameter(0.0)
    x = opti.variable(init_guess=0.0)
    opti.subject_to(x == np.gradient_of(root, p))
    slopes = []
    for value in (0.0, -2.0, 0.0):
        opti.set_value(p, value)
        slopes.append(opti.solve(verbose=False)(x))
    assert slopes[2] == pytest.approx(slopes[0], rel=1e-9)


def test_the_solves_inside_are_freed():
    """
    The problems inside live as long as what refers to them: a nested `np.gradient_of()` kept one forever, and so did each
    result of tensors.
    """
    problems = []

    def root(p):
        opti = asb.Opti()
        problems.append(weakref.ref(opti))
        y = opti.variable(init_guess=1.0)
        opti.subject_to(y**3 == p)
        return opti.solve(verbose=False)(y)

    assert np.gradient_of(lambda p: np.gradient_of(root, p), 2.0) == pytest.approx(-2 / 9 * 2 ** (-5 / 3), rel=1e-7)
    gc.collect()
    assert problems and all(problem() is None for problem in problems)
    # Also those that an outer solve evaluated, through a derivative: the keys of `_unsolved._steps` kept them
    opti = asb.Opti()
    x = opti.variable(init_guess=1.5)
    opti.minimize((np.gradient_of(root, x) - 0.2) ** 2)
    opti.solve(verbose=False)
    del opti, x
    gc.collect()
    assert all(problem() is None for problem in problems)
    torch = pytest.importorskip("torch")
    # Tensors: with no derivatives, or of the first or the second order, and after 200 gradients, the process holds no more
    p = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    for order in (0, 1, 2):
        y = root(p)
        for k in range(order):
            (y,) = torch.autograd.grad(y, p, create_graph=k < order - 1)
        del y
        gc.collect()
        assert all(problem() is None for problem in problems), order
    objects = len(gc.get_objects())
    for _ in range(200):
        torch.autograd.grad(root(p), p)
    gc.collect()
    assert all(problem() is None for problem in problems)
    assert len(gc.get_objects()) < objects + 1000  # (An `Opti` alone has more)


def test_a_solve_inside_that_fails():
    """
    At numbers, its error goes to the user. In a solve, the point has no values, and the solver's error says why. Then the
    problems inside are freed: their errors were kept, and so their frames.
    """
    problems = []

    def root(x):
        opti = asb.Opti()
        problems.append(weakref.ref(opti))
        y = opti.variable(init_guess=1.0, lower=0)
        opti.subject_to(y**2 == x)
        return opti.solve(verbose=False, max_iter=50)(y)

    with pytest.raises(asb.Opti.SolveError):
        np.gradient_of(root, -1.0)
    opti = asb.Opti()
    x = opti.variable(init_guess=2.0)
    opti.subject_to(x == -1)
    opti.minimize(np.gradient_of(root, x))
    with pytest.raises(asb.Opti.SolveError, match="A solve inside the model failed"):
        opti.solve(verbose=False, max_iter=20)
    del opti, x
    gc.collect()
    assert problems and all(problem() is None for problem in problems)
    torch = pytest.importorskip("torch")
    with pytest.raises(asb.Opti.SolveError):
        root(torch.tensor(-1.0, dtype=torch.float64, requires_grad=True))
    gc.collect()
    assert all(problem() is None for problem in problems)


class _Slopes(asb.ImplicitAnalysis):
    """An analysis of a user's that takes derivatives of its own unknowns, as a `Trim(opti=...)` inside it does."""

    @asb.ImplicitAnalysis.initialize
    def __init__(self, p, *, opti=None):
        self.x = self.opti.variable(init_guess=1.0)
        self.opti.subject_to(self.x**3 + self.x == p)
        self.slope = np.gradient_of(lambda a: np.sin(a) * p, self.x)  # cos(x) p
        self.column = _unsolved.jacobian_columns(lambda c: np.exp(self.x * (1 + c)) * p, np.zeros(1))[0]  # x exp(x) p


def test_tensors_through_derivatives_of_unknowns_inside(jax_with_double_precision):
    """
    The derivatives of unknowns inside an analysis have derivatives by tensors of PyTorch and arrays of JAX, of each order,
    as by `np.gradient_of()`: they raised a NotImplementedError ("... do not go through expressions of CasADi"), as the
    `Glide` of the guide on flight conditions, which takes its static margin from a `Trim(opti=...)` inside.
    """
    torch = pytest.importorskip("torch")
    jax = jax_with_double_precision
    for name in ("slope", "column"):
        f = lambda p: np.sum(getattr(_Slopes(p), name))
        first, second = np.gradient_of(f, 3.0), np.gradient_of(lambda p: np.gradient_of(f, p), 3.0)
        for dtype, rel in ((torch.float64, 1e-7), (torch.float32, 1e-4)):
            p = torch.tensor(3.0, dtype=dtype, requires_grad=True)
            (d1,) = torch.autograd.grad(f(p), p, create_graph=True)
            (d2,) = torch.autograd.grad(d1, p)
            assert (d1.item(), d2.item()) == pytest.approx((first, second), rel=rel), (name, dtype)
        assert torch.func.grad(torch.func.grad(f))(torch.tensor(3.0, dtype=torch.float64)).item() == pytest.approx(second, rel=1e-7)
        assert float(jax.grad(jax.grad(f))(3.0)) == pytest.approx(second, rel=1e-7)
        assert float(jax.jit(jax.grad(f))(3.0)) == pytest.approx(first, rel=1e-7)


def test_a_root_inside_a_root_that_holds_a_choice(jax_with_double_precision):
    """
    Under `jax.jit(hold_at)`, a root inside the residual of another, whose residual makes a choice, replays it: its first
    run, within a later run of the outer residual, kept no choices, and its own later run raised "chose 'M' more often".
    """
    from aerosandbox.numpy._dispatch import hold

    jax = jax_with_double_precision

    def solve(residual, derivative, start, x):  # With numbers, also where JAX traces: 200 Newton steps
        def newton(a):
            y = start
            for _ in range(200):
                y -= residual(y, float(a)) / derivative(y, float(a))
            return onp.asarray(y)

        if isinstance(x, (jax.Array, jax.core.Tracer)):
            return jax.pure_callback(newton, jax.ShapeDtypeStruct((), jax.numpy.float64), jax.lax.stop_gradient(x))
        return newton(np.get_value(x))

    def inner(q):  # y^3 + y = |q|
        root = solve(lambda y, q: y**3 + y - abs(q), lambda y, q: 3 * y**2 + 1, 0.5, q)
        return np.differentiate_root(lambda y: y**3 + y - q * hold(np.sign, q, message="M"), root)

    def inner_numbers(q):
        y = 0.5
        for _ in range(60):
            y -= (y**3 + y - abs(q)) / (3 * y**2 + 1)
        return y

    def outer(p):  # x + inner(x p) = 1
        root = solve(lambda x, p: x + inner_numbers(x * p) - 1, lambda x, p: 1.3, 0.5, p)
        return np.differentiate_root(lambda x: x + inner(x * p) - 1, root)

    f = jax.jit(np.hold_at(outer, jax.numpy.array(2.0)))
    assert float(jax.grad(f)(2.0)) == pytest.approx(float(jax.grad(outer)(2.0)), rel=1e-9)
    assert float(jax.grad(jax.grad(f))(2.0)) == pytest.approx(0.05754883766, rel=1e-8)
