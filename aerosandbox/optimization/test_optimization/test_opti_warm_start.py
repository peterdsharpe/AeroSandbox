import aerosandbox as asb
import aerosandbox.numpy as np
import pytest


def test_warm_start():
    ### Set up an optimization problem

    opti = asb.Opti()

    x = opti.variable(init_guess=10)

    opti.minimize(x**4)

    ### Now, solve the optimization problem and print out how many iterations were needed to solve it.

    sol = opti.solve(verbose=False)
    n_iterations_1 = sol.stats()["iter_count"]
    print(f"First run: Solved in {n_iterations_1} iterations.")

    ### Then, set the initial guess of the Opti problem to the solution that was found.
    opti.set_initial_from_sol(sol)

    ### Then, re-solve the problem and print how many iterations were now needed.
    sol = opti.solve(verbose=False)
    n_iterations_2 = sol.stats()["iter_count"]
    print(f"Second run: Solved in {n_iterations_2} iterations.")

    ### Assert that fewer iterations were needed after a warm-start.
    assert n_iterations_2 < n_iterations_1


def test_warm_start_of_dual_variables():
    """
    Starting from the dual variables, too, should save iterations. (IPOPT used to ignore their initial values.)
    """

    def count_iterations(initialize_duals: bool) -> int:
        N = 50
        time = np.linspace(0, 1, N)
        opti = asb.Opti()
        distance = opti.parameter(1)
        x = opti.variable(init_guess=time)
        v = opti.variable(init_guess=1, n_vars=N)
        a = opti.variable(init_guess=0, n_vars=N, lower_bound=-5, upper_bound=5)
        opti.constrain_derivative(v, x, with_respect_to=time)
        opti.constrain_derivative(a, v, with_respect_to=time)
        opti.subject_to([x[0] == 0, x[-1] == distance, v[0] == 0, v[-1] == 0])
        opti.minimize(np.mean(a**2))

        opti.set_initial_from_sol(
            opti.solve(verbose=False), initialize_duals=initialize_duals
        )
        sol = opti.solve({distance: 1.001}, verbose=False)
        assert sol(x[-1]) == pytest.approx(1.001)
        return sol.stats()["iter_count"]

    assert count_iterations(initialize_duals=True) < count_iterations(
        initialize_duals=False
    )


if __name__ == "__main__":
    pytest.main()
