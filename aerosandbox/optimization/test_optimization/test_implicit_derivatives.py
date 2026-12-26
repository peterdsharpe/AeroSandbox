"""
The solution of an `Opti` problem has derivatives by the tensors of PyTorch and the arrays of JAX in it.

So do the results of all analyses that contain a solver, see also `test_pytorch.py`.
"""

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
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
    """An optimum where a bound and a constraint are active, and another constraint is not."""
    opti = asb.Opti()
    x = opti.variable(init_guess=[1.0, 2.0], upper_bound=p[2])
    y = opti.variable(init_guess=1)
    opti.subject_to([x[0] + y >= p[0], x[0] - x[1] <= 100])
    opti.maximize(
        -((x[0] - p[1]) ** 2) - (x[1] - 3) ** 2 * p[0] - y**4 - x[0] * y * p[1]
    )
    sol = opti.solve(verbose=False, options={"ipopt.tol": 1e-12})
    return sol(x[0] * y * p[0] + x[1] ** 2 * p[1])


def bend_spar(p):
    return TubeSparBendingStructure(
        length=p[0] * 10,
        diameter_function=0.1,
        wall_thickness_function=lambda y: 1e-3 * p[1] * (1.2 - y / 10 / p[0]),
        bending_distributed_force_function=30 * p[2],
        points_per_point_load=10,
    ).u[-1]


def integrate(p, method="LSODA"):
    """A stiff oscillator, with a start and a duration that are inputs, too."""

    def get_rates(t, y):
        return np.stack([y[1], 20 * p[0] * (1 - y[0] ** 2) * y[1] - y[0] * np.cos(t)])

    options = dict(method=method, rtol=1e-9, atol=1e-9)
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


@pytest.mark.parametrize("method", ["RK23", "RK45", "DOP853", "Radau", "BDF"])
def test_integrators(method):
    torch = pytest.importorskip("torch")
    p = torch.tensor(P, dtype=torch.float64, requires_grad=True)
    gradients = [
        torch.autograd.grad(integrate(p, m), p)[0].numpy() for m in (method, "LSODA")
    ]
    assert gradients[0] == pytest.approx(gradients[1], rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("function", FUNCTIONS)
def test_jax(function):
    jax = pytest.importorskip("jax")
    with jax.enable_x64(True):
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


def test_not_enough_equations():
    torch = pytest.importorskip("torch")
    opti = asb.Opti()
    x = opti.variable(init_guess=[1, 2])
    opti.subject_to(x[0] == torch.tensor(1.0))
    sol = opti.solve(verbose=False)
    with pytest.raises(ValueError, match="2 variables, but 1 equations"):
        sol(x)


def test_analysis_joins_the_problem_of_its_inputs():
    opti = asb.Opti()
    length = opti.variable(init_guess=5)
    spar = TubeSparBendingStructure(
        length=length,
        diameter_function=0.1,
        wall_thickness_function=1e-3,
        bending_distributed_force_function=30,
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
        bending_distributed_force_function=30,
    ).u[-1]
