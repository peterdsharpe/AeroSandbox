"""Every engine of `Opti` must find the same optimum."""

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

pytest.importorskip("torch")


def make_wing_problem():
    """A drone in cruise, with a variable on a logarithmic scale, a parameter, and an airfoil."""
    opti = asb.Opti()
    mass = opti.parameter(2.0)
    area = opti.variable(init_guess=0.5, log_transform=True, lower_bound=0.1)
    aspect_ratio = opti.variable(init_guess=8, lower_bound=2, upper_bound=15)
    speed = opti.variable(init_guess=15, lower_bound=9)
    alpha = opti.variable(init_guess=3, lower_bound=-5, upper_bound=12)
    chord = (area / aspect_ratio) ** 0.5
    aero = asb.KulfanAirfoil("naca2412").get_aero_from_neuralfoil(
        alpha=alpha, Re=speed * chord / 1.5e-5, model_size="xsmall"
    )
    q = 0.5 * 1.225 * speed**2
    CD = aero["CD"] + 0.02 + aero["CL"] ** 2 / (np.pi * 0.8 * aspect_ratio)
    opti.subject_to(q * area * aero["CL"] == 9.81 * (mass + 2 * area))
    opti.minimize(q * area * CD)
    return opti, [area, aspect_ratio, speed, alpha]


def make_trajectory_problem():
    """Move a block over a distance of 1 with the least effort. Its states are the columns of a matrix."""
    n = 21
    opti = asb.Opti()
    time = np.linspace(0, 1, n)
    state = opti.variable(init_guess=np.stack([time, np.ones(n)], axis=1), scale=1)
    force = opti.variable(init_guess=np.zeros(n), scale=1, upper_bound=5)
    steps = np.diff(time).reshape(-1, 1)
    rates = np.stack([state[:, 1], force], axis=1)
    opti.subject_to(np.diff(state, axis=0) == steps * (rates[1:] + rates[:-1]) / 2)
    opti.subject_to([state[0] == 0, state[-1] == np.array([1, 0])])
    weights = np.ones(n)
    weights[[0, -1]] = 0.5
    opti.minimize(np.sum(weights * force**2) / (n - 1))
    return opti, [state, force]


@pytest.mark.parametrize("make_problem", [make_wing_problem, make_trajectory_problem])
@pytest.mark.filterwarnings("ignore::FutureWarning")  # From PyTorch itself
def test_same_optimum(make_problem):
    opti, variables = make_problem()
    expected = opti.solve(verbose=False)
    sol = opti.solve(verbose=False, engine="torch")
    for x in variables:
        assert sol(x) == pytest.approx(expected(x), rel=1e-5, abs=1e-6)
    iterations = expected.stats()["iter_count"]
    assert sol.stats()["iter_count"] == pytest.approx(iterations, abs=3)


def test_unknowns_and_tensors_do_not_mix():
    import torch

    opti = asb.Opti()
    tensor = torch.tensor(2.0, requires_grad=True)
    with pytest.raises(TypeError, match="get_value"):
        opti.variable(init_guess=tensor)
    with pytest.raises(TypeError, match="get_value"):
        np.maximum(opti.variable(init_guess=1), tensor)


if __name__ == "__main__":
    pytest.main([__file__])
