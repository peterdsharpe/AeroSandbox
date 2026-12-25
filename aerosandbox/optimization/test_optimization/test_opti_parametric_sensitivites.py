import aerosandbox as asb
import aerosandbox.numpy as np
import pytest


def test_dual_variable_is_the_sensitivity():
    """A dual variable has the size of the derivative of the optimum with respect to its limit."""
    opti = asb.Opti()
    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)
    r = opti.parameter()
    f = (1 - x) ** 2 + (y - x**2) ** 2
    opti.minimize(f)
    dual = opti.subject_to(x**2 + y**2 <= r)

    f_minus, sol, f_plus = (
        opti.solve({r: value}, verbose=False) for value in (0.999, 1, 1.001)
    )
    derivative = (f_plus(f) - f_minus(f)) / 0.002
    assert sol(dual) == pytest.approx(-derivative, rel=1e-3)
    assert sol.sensitivity(r) == pytest.approx(derivative, rel=1e-3)
    assert opti.solve({r: 3}, verbose=False)(dual) == pytest.approx(0, abs=1e-6)


def assert_sensitivities_match_resolves(opti, objective, parameters):
    """
    Compares `OptiSol.sensitivity()` with central finite differences of re-solved problems.
    """
    sol = opti.solve(verbose=False)

    for parameter in parameters:
        value = sol(parameter)
        sensitivity = np.atleast_1d(sol.sensitivity(parameter))
        assert np.shape(sol.sensitivity(parameter)) == np.shape(value)

        for i in range(np.length(value)):
            step = np.zeros(np.length(value))
            step[i] = 1e-4 * np.atleast_1d(value)[i]
            f_plus, f_minus = (
                opti.solve(
                    {parameter: value + sign * step},
                    verbose=False,
                    options={"ipopt.tol": 1e-10},
                )(objective)
                for sign in (1, -1)
            )
            # Compare in units of the objective, per relative change of the parameter
            assert sensitivity[i] * np.atleast_1d(value)[i] == pytest.approx(
                (f_plus - f_minus) / 2e-4, abs=1e-6 * abs(sol(objective)) + 1e-12
            )

        opti.set_value(parameter, value)

    return sol


def test_sensitivity_cruise_exponents():
    """
    Minimum-power cruise, where the optimum is a power law of the parameters, with known exponents (docs/book, chapter
    "Solvers and solutions"): P ~ W^1.5 * CD0^0.25 * rho^-0.5.
    """
    opti = asb.Opti()
    W = opti.parameter(8000)
    CD0 = opti.parameter(0.030)
    CL_max = opti.parameter(1.6)
    rho = opti.parameter(1.225)
    V = opti.variable(init_guess=30)
    CL = opti.variable(init_guess=1)
    q = 0.5 * rho * V**2
    opti.subject_to(q * 10 * CL == W)
    opti.subject_to(CL <= CL_max)
    opti.minimize(q * 10 * (CD0 + CL**2 / (np.pi * 8 * 0.9)) * V)
    sol = opti.solve(verbose=False)

    for parameter, exponent in {W: 1.5, CD0: 0.25, CL_max: 0, rho: -0.5}.items():
        assert sol.sensitivity(parameter, normalized=True) == pytest.approx(
            exponent, abs=1e-5
        )


def test_sensitivity_discussion_126():
    """
    The example of https://github.com/peterdsharpe/AeroSandbox/discussions/126, which gives -0.121.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)
    r = opti.parameter(1)
    opti.subject_to(x**2 + y**2 <= r)
    opti.minimize((1 - x) ** 2 + 100 * (y - x**2) ** 2)

    assert opti.solve(verbose=False).sensitivity(r) == pytest.approx(-0.121, abs=1e-3)


@pytest.mark.parametrize(
    "maximize, detect_simple_bounds", [(False, False), (True, True)]
)
def test_sensitivity_parameters_in_bounds(maximize, detect_simple_bounds):
    """
    Bounds that contain parameters are not part of `opti.g`, so they are easy to forget. This tests them in every form.
    """
    opti = asb.Opti()
    lower = opti.parameter(1.5)
    lower_vector = opti.parameter(np.array([1, 2, 3]))
    upper = opti.parameter(-2.5)
    lower_double = opti.parameter(0.5)
    upper_double = opti.parameter(4)
    target = opti.parameter(3.5)
    lower_var, lower_log, upper_log = (opti.parameter(v) for v in (1.2, 1.3, 0.3))
    unused = opti.parameter(1)

    x = opti.variable(init_guess=5, n_vars=8)
    opti.subject_to(
        [
            x[0] >= lower,
            upper**3 >= x[1],
            asb.Opti.bounded(lower_double, x[2], upper_double),
            asb.Opti.bounded(-9, x[3], -upper_double),
            2 * x[4] == target,
            x[5:] >= lower_vector,
        ]
    )
    y = opti.variable(init_guess=2, lower_bound=lower_var)
    z = opti.variable(init_guess=2, scale=3, log_transform=True, lower_bound=lower_log)
    w = opti.variable(
        init_guess=0.1, scale=3, log_transform=True, upper_bound=upper_log
    )
    f = 3 + np.sum(x**2) + y**2 + z**2 + 1 / w
    if maximize:
        opti.maximize(-f)
        f = -f
    else:
        opti.minimize(f)

    def solve(parameter_mapping=None, **kwargs):
        return asb.Opti.solve(
            opti,
            parameter_mapping,
            detect_simple_bounds=detect_simple_bounds,
            **kwargs,
        )

    opti.solve = solve
    parameters = [lower, lower_vector, upper, lower_double, upper_double, target]
    parameters += [lower_var, lower_log, upper_log]
    sol = assert_sensitivities_match_resolves(opti, f, parameters)

    sign = -1 if maximize else 1
    assert sol.sensitivity(lower) == pytest.approx(sign * 2 * 1.5, rel=1e-6)
    assert sol.sensitivity(lower_vector) == pytest.approx(
        sign * 2 * np.array([1, 2, 3]), rel=1e-6
    )
    assert sol.sensitivity(unused) == 0


def make_simpleac(maximize=False, **opti_kwargs):
    """
    The SimPleAC aircraft sizing problem, as in docs/book, chapter "Aircraft sizing", plus a bound on speed.
    """
    opti = asb.Opti(**opti_kwargs)

    parameters = p = {
        name: opti.parameter(value, name=name)
        for name, value in {
            "g": 9.81,  # gravitational acceleration [m/s^2]
            "mu": 1.775e-5,  # air viscosity [kg/m/s]
            "rho": 1.23,  # air density [kg/m^3]
            "rho_f": 817,  # fuel density [kg/m^3]
            "C_Lmax": 1.6,  # max C_L, flaps down [-]
            "e": 0.92,  # Oswald efficiency factor [-]
            "k": 1.17,  # form factor [-]
            "N_ult": 3.3,  # ultimate load factor [-]
            "S_wetratio": 2.075,  # wetted area / reference area [-]
            "tau": 0.12,  # airfoil thickness-to-chord ratio [-]
            "W_W_coeff1": 2e-5,  # wing weight coefficient 1 [1/m]
            "W_W_coeff2": 60,  # wing weight coefficient 2 [Pa]
            "Range": 1000e3,  # mission range [m]
            "TSFC": 0.6 / 3600,  # thrust-specific fuel consumption [1/s]
            "V_min": 25,  # landing speed limit [m/s]
            "W_0": 6250,  # fixed weight [N]
            "V_cruise_min": 60,  # cruise speed limit [m/s]
        }.items()
    }

    def positive(size, **kwargs):
        return opti.variable(
            init_guess=size, scale=size, log_transform=True, _stacklevel=2, **kwargs
        )

    AR = positive(10, category="Aspect ratio")
    S = positive(10)
    V = positive(100, lower_bound=p["V_cruise_min"])
    W = positive(10000)
    C_L = positive(1)
    W_f = positive(3000)
    V_f_fuse = positive(1)

    W_w = p["W_W_coeff2"] * S + (
        p["W_W_coeff1"] / p["tau"] * p["N_ult"] * AR**1.5
    ) * np.sqrt((p["W_0"] + V_f_fuse * p["rho_f"] * p["g"]) * W * S)
    Re = (p["rho"] / p["mu"]) * V * np.sqrt(S / AR)
    C_D = (
        V_f_fuse / 10 / S
        + p["k"] * 0.074 / Re**0.2 * p["S_wetratio"]
        + C_L**2 / (np.pi * AR * p["e"])
    )
    D = 0.5 * p["rho"] * V**2 * S * C_D
    V_f_wing = 0.03 * S**1.5 / np.sqrt(AR) * p["tau"]

    opti.subject_to(
        [
            W >= p["W_0"] + W_w + W_f,
            p["W_0"] + W_w + 0.5 * W_f <= 0.5 * p["rho"] * S * C_L * V**2,
            W <= 0.5 * p["rho"] * S * p["C_Lmax"] * p["V_min"] ** 2,
            W_f >= p["TSFC"] * p["Range"] / V * D,
            V_f_wing + V_f_fuse >= W_f / (p["g"] * p["rho_f"]),
        ]
    )
    if maximize:
        opti.maximize(-W_f)
    else:
        opti.minimize(W_f)

    return opti, W_f, parameters, AR


def test_sensitivity_simpleac():
    opti, W_f, parameters, _ = make_simpleac()
    sol = assert_sensitivities_match_resolves(opti, W_f, parameters.values())

    ### The report should agree, and be sorted.
    report = sol.sensitivity_report()
    assert report["objective"] == pytest.approx(sol(W_f))
    assert len(report["parameters"]) == len(parameters)
    for entry in report["parameters"]:
        parameter = parameters[entry["parameter"]]
        assert entry["sensitivity"] == sol.sensitivity(parameter)
        assert entry["normalized"] == sol.sensitivity(parameter, normalized=True)
        assert entry["value"] == sol(parameter)
    assert report["parameters"][0]["parameter"] == "V_min"

    ### The importance of a constraint should be that of its limit.
    constraints = {entry["constraint"]: entry for entry in report["constraints"]}
    assert len(constraints) == 6
    assert all(entry["tight"] for entry in constraints.values())
    assert constraints["V (lower bound)"]["normalized"] == pytest.approx(
        sol.sensitivity(parameters["V_cruise_min"], normalized=True)
    )
    assert constraints["W_f >= p['TSFC'] * p['Range'] / V * D"][
        "normalized"
    ] == pytest.approx(sol.sensitivity(parameters["Range"], normalized=True))
    assert "V_min" in str(report)


def test_coarse_sweep_with_warm_starts():
    """
    By default, a sweep should not start from the dual variables. Here, the parameter changes a lot between the solves,
    and with the duals of the last solution, the second solve fails.
    """
    opti, W_f, parameters, _ = make_simpleac()
    sols = opti.solve_sweep(
        {parameters["W_0"]: np.linspace(1000, 20000, 6)},
        update_initial_guesses_between_solves=True,
        verbose=False,
    )
    assert [sol(W_f) for sol in sols] == pytest.approx(
        [173, 736, 1262, 1765, 2243, 2735], abs=1
    )


def test_sensitivity_of_maximized_objective_to_frozen_variable():
    opti, W_f, parameters, AR = make_simpleac(
        maximize=True, variable_categories_to_freeze=["Aspect ratio"]
    )
    sol = assert_sensitivities_match_resolves(
        opti, -W_f, [parameters["Range"], parameters["V_min"], AR]
    )
    assert sol.sensitivity(AR) > 0  # The optimal aspect ratio is larger than 10.

    report = sol.sensitivity_report()
    assert report["objective"] == pytest.approx(-sol(W_f))
    assert [e["parameter"] for e in report["parameters"] if e["frozen"]] == ["AR"]
    assert "AR (frozen)" in str(report)
    assert not {e["constraint"]: e for e in report["constraints"]}["V (lower bound)"][
        "tight"
    ]


def test_sensitivity_of_modified_problem():
    """
    A solution should keep its sensitivities if its problem is then changed, or solved for other parameters.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=5)
    x_min = opti.parameter(3)
    opti.subject_to(x >= x_min)
    opti.minimize(x**2)
    sol = opti.solve(verbose=False)

    opti.solve({x_min: 10}, verbose=False)
    opti.subject_to(x >= 2 * opti.parameter(1))
    opti.maximize(-3 * x)

    assert sol.sensitivity(x_min) == pytest.approx(6)
    assert sol.sensitivity(x_min, normalized=True) == pytest.approx(2)
    assert sol.sensitivity_report()["objective"] == pytest.approx(9)


def test_sensitivity_errors():
    opti = asb.Opti()
    x = opti.variable(init_guess=5)
    x_min = opti.parameter(np.array([3, 4]))
    opti.subject_to(x >= x_min)
    opti.minimize(x**2)

    sol = opti.solve(verbose=False)
    for not_a_parameter in (x, 3.0, 2 * x_min, x_min[0], asb.Opti().parameter(3)):
        with pytest.raises(ValueError, match="must be exactly what"):
            sol.sensitivity(not_a_parameter)

    opti.subject_to(x <= 1)
    with pytest.warns(UserWarning):
        sol = opti.solve(verbose=False, behavior_on_failure="return_last")
    with pytest.raises(RuntimeError, match="did not converge"):
        sol.sensitivity(x_min)


def test_sensitivity_report_with_zero_and_infinite_limits():
    """
    A limit of zero does not change if you change it by 1%, but should not hide the worth of the other limits.
    """
    terrain = np.array([0, 100, 200, 300])
    opti = asb.Opti()
    h = opti.variable(init_guess=100, n_vars=4)
    opti.subject_to(h >= terrain)
    w = opti.variable(init_guess=10, n_vars=4)
    for i in range(4):
        opti.subject_to(w[i] >= terrain[i])
    only_zero = opti.variable(init_guess=1)
    opti.subject_to(only_zero >= 0)
    partly_bounded = opti.variable(
        init_guess=np.ones(2), lower_bound=0.5, upper_bound=np.array([np.inf, 2])
    )
    opti.minimize(np.sum(h) + np.sum(w) + only_zero + np.sum(partly_bounded))
    report = opti.solve(verbose=False).sensitivity_report()

    worth = {e["constraint"]: e["normalized"] for e in report["constraints"]}
    assert worth["h >= terrain"] == pytest.approx(600 / 1201, rel=1e-5)
    assert worth["w[i] >= terrain[i]"] == pytest.approx(600 / 1201, rel=1e-5)
    assert worth["partly_bounded (lower bound)"] == pytest.approx(1 / 1201, rel=1e-5)
    assert worth["partly_bounded (upper bound)"] == pytest.approx(0, abs=1e-6)
    assert np.isnan(worth["only_zero >= 0"])
    assert report["constraints"][-1]["constraint"] == "only_zero >= 0"


def test_sensitivity_report_of_minimal_problem():
    opti = asb.Opti()
    x = opti.variable(init_guess=5)
    opti.minimize((x - 1) ** 2)
    report = opti.solve(verbose=False).sensitivity_report()

    assert report["parameters"] == []
    assert report["constraints"] == []


def test_sensitivity_of_an_objective_of_zero():
    """Its change in percent is undefined."""
    opti = asb.Opti()
    p = opti.parameter(2)
    x = opti.variable(init_guess=1)
    opti.subject_to(x >= p)
    opti.minimize(0 * x)
    sol = opti.solve(verbose=False)
    assert sol.sensitivity(p) == pytest.approx(0)
    with pytest.raises(ValueError, match="objective is zero"):
        sol.sensitivity(p, normalized=True)
    report = sol.sensitivity_report()
    assert np.isnan(report["parameters"][0]["normalized"])
    assert np.isnan(report["constraints"][0]["normalized"])


def test_sensitivity_report_as_text():
    """It says which numbers are missing, and shortens long lists."""
    opti = asb.Opti()
    load = opti.parameter(2)
    vector = opti.parameter(np.ones(3))
    x = opti.variable(init_guess=1, n_vars=25)
    for i in range(25):
        opti.subject_to(x[i] >= load * (i + 1))
    y = opti.variable(init_guess=1, lower_bound=0)
    opti.minimize(np.sum(x) + y + np.sum(vector))
    text = str(opti.solve(verbose=False).sensitivity_report())

    assert text.startswith("Objective: 653 (minimized)")
    (row,) = [line for line in text.splitlines() if line.startswith("  load")]
    assert row.split()[1:4] == ["+0.995", "+325", "2"]  # 650 / 653, sum of 1 to 25
    assert "[3 values]" in text
    assert '"-": this is undefined, since the limit is zero.' in text
    assert "y (lower bound)" in text
    assert "Loose constraints: 0 of 2" in text
