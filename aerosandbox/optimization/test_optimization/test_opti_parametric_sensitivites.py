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
                    tolerance=1e-10,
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
    Minimum-power cruise, where the optimum is a power law of the parameters, with known exponents (docs/guides/
    solvers-and-solutions.qmd): P ~ W^1.5 * CD0^0.25 * rho^-0.5.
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

    x = opti.variable(init_guess=5, shape=8)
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
    y = opti.variable(init_guess=2, lower=lower_var)
    z = opti.variable(init_guess=2, scale=3, log_transform=True, lower=lower_log)
    w = opti.variable(
        init_guess=0.1, scale=3, log_transform=True, upper=upper_log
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

    opti.solve = solve  # Only for this test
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
    The SimPleAC aircraft sizing problem, as in docs/guides/aircraft-sizing.qmd, plus a bound on speed.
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
    V = positive(100, lower=p["V_cruise_min"])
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
        warm_start=True,
        verbose=False,
    )
    assert [sol(W_f) for sol in sols] == pytest.approx(
        [173, 736, 1262, 1765, 2243, 2735], abs=1
    )


def test_sensitivity_of_maximized_objective_to_frozen_variable():
    opti, W_f, parameters, AR = make_simpleac(
        maximize=True, freeze=["Aspect ratio"]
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
            sol.sensitivity(not_a_parameter)  # ty: ignore[invalid-argument-type]  # On purpose

    opti.subject_to(x <= 1)
    with pytest.warns(UserWarning):
        sol = opti.solve(verbose=False, on_failure="last")
    with pytest.raises(RuntimeError, match="did not converge"):
        sol.sensitivity(x_min)

    # Of a point that the solver did not reach, one error that says so
    for ask in (lambda s: s.sensitivity_report(), lambda s: s.sensitivity(x_min), lambda s: s.sensitivity_to(x**2)):
        with pytest.raises(RuntimeError, match=r"the solver did not run for this point, as for `opti.initial\(\)`"):
            ask(opti.initial())


def test_sensitivity_report_with_zero_and_infinite_limits():
    """
    A limit of zero does not change if you change it by 1%, but should not hide the worth of the other limits.
    """
    terrain = np.array([0, 100, 200, 300])
    opti = asb.Opti()
    h = opti.variable(init_guess=100, shape=4)
    opti.subject_to(h >= terrain)
    w = opti.variable(init_guess=10, shape=4)
    for i in range(4):
        opti.subject_to(w[i] >= terrain[i])
    only_zero = opti.variable(init_guess=1)
    opti.subject_to(only_zero >= 0)
    partly_bounded = opti.variable(
        init_guess=np.ones(2), lower=0.5, upper=np.array([np.inf, 2])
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


def _sheet(maximize: bool = False):
    """
    The least width + height of an area of 4, with a width of at most 1.5 (so the height is 8/3), a ballast whose
    bound of 0 is hit, and a floor of 1, written as a limit of zero; the objective in named terms.
    """
    opti = asb.Opti()
    width_max = opti.parameter(1.5)
    w = opti.variable(init_guess=1, lower=0.1)
    h = opti.variable(init_guess=1, lower=0.1)
    ballast = opti.variable(init_guess=1, lower=0, scale=2)
    floor = opti.variable(init_guess=2)
    terms = {"width": w, "height": h, "ballast": ballast, "floor": floor}
    if maximize:
        opti.maximize({name: -term for name, term in terms.items()})
    else:
        opti.minimize(terms)
    opti.subject_to(w * h >= 4, name="area", source="physics")
    opti.subject_to(w <= width_max, name="width", scale=0.1, why="the widest sheet sold", source="stock")
    opti.subject_to(floor - 1 >= 0, name="floor")
    return opti, width_max, w, h


def test_sensitivity_report_gives_each_limit_a_sensitivity_per_step():
    """
    A limit's sensitivity is what easing it by a step gains the objective, in its units: the step is its `scale`, else 1% of
    it, for a bound of zero 1% of the variable's scale, else none. The report ranks by it, says why each limit is
    there, and gives the objective's terms.
    """
    opti, width_max, w, h = _sheet()
    sol = opti.solve(verbose=False, tolerance=1e-12)
    assert sol(w) == pytest.approx(1.5) and sol(h) == pytest.approx(8 / 3)
    objective = 1.5 + 8 / 3 + 0 + 1
    report = sol.sensitivity_report()
    limits = {e["constraint"]: e for e in report["constraints"]}
    # d(objective) / d(width_max) = 1 - 4 / 1.5 ** 2, over a step of 0.1
    assert limits["width"]["sensitivity_per_step"] == pytest.approx(abs(sol.sensitivity(width_max)) * 0.1, rel=1e-6)
    assert limits["width"]["sensitivity_per_step"] == pytest.approx((4 / 1.5**2 - 1) * 0.1, rel=1e-6)
    assert limits["width"]["sensitivity_percent"] == pytest.approx(100 * limits["width"]["sensitivity_per_step"] / objective, rel=1e-6)
    assert limits["width"]["step"] == pytest.approx(0.1)
    assert limits["area"]["sensitivity_per_step"] == pytest.approx(0.04 / 1.5, rel=1e-6)  # 1% of 4, at d(objective) / d(area) = 1 / w
    assert limits["area"]["sensitivity_percent"] == pytest.approx(limits["area"]["normalized"], rel=1e-6)  # As "% per %"
    assert limits["ballast (lower bound)"]["sensitivity_per_step"] == pytest.approx(0.02, rel=1e-6)  # 1% of its scale of 2
    assert limits["ballast (lower bound)"]["step"] == pytest.approx(0.02)
    assert np.isnan(limits["floor"]["sensitivity_per_step"]) and limits["floor"]["tight"]
    assert [e["constraint"] for e in report["constraints"][:3]] == ["width", "area", "ballast (lower bound)"]
    assert report["constraints"][-1]["constraint"] == "floor"  # No sensitivity: last
    assert (limits["width"]["source"], limits["width"]["why"]) == ("stock", "the widest sheet sold")
    assert (limits["area"]["source"], limits["area"]["why"], limits["area"]["kind"]) == ("physics", None, "constraint")
    assert report["terms"] == pytest.approx({"width": 1.5, "height": 8 / 3, "ballast": 0, "floor": 1}, abs=1e-6)
    assert report["objective"] == pytest.approx(objective)
    text = str(report)
    assert "the sum of:" in text and "width: the widest sheet sold" in text and "stock" in text
    assert "give the constraint a `scale`" in text

    # Solved again with the width eased by half a step, the objective gains about that much
    eased = opti.solve({width_max: 1.55}, verbose=False, tolerance=1e-12)
    assert sol.objective - eased.objective == pytest.approx(limits["width"]["sensitivity_per_step"] / 2, rel=0.1)

    with pytest.raises(ValueError, match="`source` is one of"):
        opti.subject_to(w >= 0, source="guess")
    with pytest.raises(TypeError, match="short text"):
        opti.subject_to(w >= 0, why=3)
    with pytest.raises(TypeError, match="dictionary of them"):
        opti.minimize({})
    with pytest.raises(ValueError, match="'span' has the shape"):
        opti.minimize({"span": np.ones(2) * w})


@pytest.mark.parametrize("maximize", [False, True])
def test_what_easing_each_limit_changes_in_each_term(maximize):
    """
    Easing the width by a step of 0.1, each term of the objective, and each result of `of`, changes to first order as
    solved again, and the terms together by the sensitivity: with named terms alone, and with `of`.
    """
    opti, width_max, w, h = _sheet(maximize)
    sol = opti.solve(verbose=False, tolerance=1e-12)
    sign = -1 if maximize else 1  # The terms as written
    for of in (None, {"area": w * h, "h": h}):
        report = sol.sensitivity_report(of=of)
        limits = {e["constraint"]: e for e in report["constraints"]}
        width = limits["width"]
        changes = width["changes"]
        assert changes["width"] == pytest.approx(sign * 0.1, rel=1e-6)
        assert changes["height"] == pytest.approx(-sign * 0.4 / 1.5**2, rel=1e-6)  # h = 4 / w
        assert changes["width"] + changes["height"] == pytest.approx(-sign * width["sensitivity_per_step"], rel=1e-6)
        assert changes["ballast"] == pytest.approx(0, abs=1e-8)
        assert "changes" not in limits["floor"]  # No step
        assert list(changes) == ["width", "height", "ballast", "floor", *(of or {})]
        text = str(report)
        assert "Easing each by a step changes:" in text and "% of obj." in text
        assert all(len(line) < 100 for line in text.splitlines() if ".py:" not in line)  # But for where each is
    assert changes["h"] == pytest.approx(-0.4 / 1.5**2, rel=1e-6)  # A result of `of`, as it is
    assert changes["area"] == pytest.approx(0, abs=1e-8)
    # As solved again, a hundredth of a step further
    eased = opti.solve({width_max: 1.501}, verbose=False, tolerance=1e-12)
    assert 100 * (eased(h) - sol(h)) == pytest.approx(changes["h"], rel=1e-2)
    # Of the parameter, from the same solve, as `sensitivity(of=...)` gives it
    (parameter,) = report["parameters"]
    assert parameter["of"]["h"]["sensitivity"] == pytest.approx(sol.sensitivity(width_max, of=h), rel=1e-9)

    with pytest.raises(ValueError, match="'height', as a term of the objective does"):
        sol.sensitivity_report(of={"height": h})
    # Without named terms or `of`, no changes, and no solve for them
    opti.minimize(w + h)
    assert all("changes" not in e for e in opti.solve(verbose=False).sensitivity_report()["constraints"])


def test_no_changes_where_the_equations_at_the_optimum_do_not_determine_them():
    """A limit that repeats another, and three at a corner of two variables: NaN, with a line that says why."""

    def report(opti, of):
        return opti.solve(verbose=False).sensitivity_report(of=of)

    opti = asb.Opti()
    x = opti.variable(init_guess=0.0)
    opti.minimize((x - 2) ** 2)
    opti.subject_to(x <= 1, name="a")
    opti.subject_to(x <= 1, name="b")
    found = report(opti, {"x": x})
    limits = {e["constraint"]: e for e in found["constraints"]}
    assert np.isnan(limits["a"]["changes"]["x"]) and np.isnan(limits["b"]["changes"]["x"])
    assert 'a: "-", since it repeats `b` here, so that its multiplier is not unique.' in str(found)

    opti = asb.Opti()
    x, y, z = (opti.variable(init_guess=0.0) for _ in range(3))
    opti.minimize(-x - y + (z - 3) ** 2)
    opti.subject_to(x <= 1, name="x cap")
    opti.subject_to(y <= 1, name="y cap")
    opti.subject_to(x + y <= 2, name="sum cap")
    opti.subject_to(z <= 2, name="z cap")
    found = report(opti, {"z": z, "x": x})
    limits = {e["constraint"]: e for e in found["constraints"]}
    assert all(np.isnan(limits[name]["changes"]["x"]) for name in ["x cap", "y cap", "sum cap"])
    assert limits["z cap"]["changes"] == pytest.approx({"z": 0.02, "x": 0}, abs=1e-8)  # 1% of 2

    # Two elements of one line of code that repeat each other
    opti = asb.Opti()
    x = opti.variable(init_guess=0.0)
    opti.minimize((x - 2) ** 2)
    for _ in range(2):
        opti.subject_to(x <= 1)
    found = report(opti, {"x": x})
    assert "it repeats another element of it here" in str(found)


@pytest.mark.parametrize("maximize", [False, True])
def test_explain_splits_the_objective_into_its_terms(maximize):
    """Each term of the objective pushes on its own, and together they push as the objective does; with the reasons."""
    opti, width_max, w, h = _sheet(maximize)
    sol = opti.solve(verbose=False, tolerance=1e-12)
    report = sol.explain(w)
    pushes = {t["term"]: t["push"] for t in report["terms"]}
    assert pushes["objective: width"] == pytest.approx(-1)  # Down by 1 per unit, with the height held
    assert "objective" not in pushes and pushes["objective: height"] == pytest.approx(0, abs=1e-8)  # The height held
    assert sum(pushes.values()) == pytest.approx(0, abs=1e-8)
    assert {t["term"]: t["source"] for t in report["terms"]}["width"] == "stock"
    assert "width (stock): the widest sheet sold" in str(report)


def test_the_printed_tight_constraints_are_the_users_limits():
    """
    The equations that AeroSandbox adds itself, as those of `derivative_of()`, are no limits that a user can ease: the
    data has them, as "model", the printed table not. A loop that gives each limit its own reason keeps each. Without
    any source, no column of them.
    """
    opti = asb.Opti()
    t = np.linspace(0, 1, 6)
    q = opti.variable(init_guess=np.zeros(6), name="q")
    q_dot = opti.derivative_of(q, with_respect_to=t, derivative_init_guess=0)
    opti.minimize(np.sum(q_dot**2))
    opti.subject_to(q[0] == 0)
    opti.subject_to(q[-1] == 1)
    for i in range(1, 5):
        opti.subject_to(q[i] <= 0.5 * t[i] + 0.25, why=f"clearance {i}")
    report = opti.solve(verbose=False).sensitivity_report()
    (model,) = [e for e in report["constraints"] if e["kind"] == "model"]
    assert model["tight"] and model["location"] not in str(report)
    (clearance,) = [e for e in report["constraints"] if e["why"]]
    assert clearance["why"] == "clearance 1; clearance 2; clearance 3; clearance 4"
    text = str(report)
    assert "q[i] <= 0.5 * t[i] + 0.25: clearance 1; clearance 2; clearance 3; clearance 4" in text
    assert "q[0] == 0" in text and "source" not in text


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
    opti = asb.Opti()
    load = opti.parameter(2)
    vector = opti.parameter(np.ones(3))
    x = opti.variable(init_guess=1, shape=25)
    for i in range(25):
        opti.subject_to(x[i] >= load * (i + 1))
    y = opti.variable(init_guess=1, lower=0)
    opti.minimize(np.sum(x) + y + np.sum(vector))
    text = str(opti.solve(verbose=False).sensitivity_report())

    assert text.startswith("Objective: 653 (minimized)")
    (row,) = [line for line in text.splitlines() if line.startswith("  load")]
    assert row.split()[1:4] == ["+0.995", "+325", "2"]  # 650 / 653, sum of 1 to 25
    assert "[3 values]" in text


def assert_derivatives_match_resolves(opti, of, parameters, **solve_options):
    """
    Compares `sol.sensitivity(p, of=y)` with central finite differences of re-solved problems, element by element.
    """
    sol = opti.solve(verbose=False, tolerance=1e-12, **solve_options)
    for parameter in parameters:
        value = np.atleast_1d(sol(parameter))
        derivatives = np.reshape(
            sol.sensitivity(parameter, of=of), (np.size(sol(of)), value.size)
        )
        for i in range(value.size):
            step = np.zeros(value.size)
            step[i] = 1e-5 * max(abs(value[i]), 1)
            more, less = (
                np.ravel(
                    opti.solve(
                        {parameter: np.reshape(value + sign * step, np.shape(sol(parameter)))},
                        verbose=False,
                        tolerance=1e-12,
                        **solve_options,
                    )(of)
                )
                for sign in (1, -1)
            )
            # To the accuracy of the step
            error = np.abs(derivatives[:, i] * step[i] - (more - less) / 2)
            assert np.all(error <= 1e-9 * (np.abs(np.ravel(sol(of))) + 1)), error
        opti.set_value(parameter, sol(parameter))
    return sol


def test_sensitivity_of_any_result_with_a_tight_inequality():
    """Rosenbrock's function in a disk, whose edge is tight: the optimal x and y, and a product of them."""
    opti = asb.Opti()
    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)
    r = opti.parameter(1)
    a = opti.parameter(1)
    opti.subject_to(x**2 + y**2 <= r)
    f = (a - x) ** 2 + 100 * (y - x**2) ** 2
    opti.minimize(f)
    sol = assert_derivatives_match_resolves(opti, [x, y, x * y], [r, a])

    assert np.shape(sol.sensitivity(r, of=[x, y, x * y])) == (3,)
    assert np.shape(sol.sensitivity([r, a], of=[x, y])) == (2, 2)
    assert np.shape(sol.sensitivity([r, a])) == (2,)
    # Of the objective, as the dual variables give it
    assert sol.sensitivity(r, of=f) == pytest.approx(sol.sensitivity(r), rel=1e-6)
    # Exact in NumPy terms: the same numbers twice
    assert np.array_equal(
        sol.sensitivity([r, a], of=[x, y]), sol.sensitivity([r, a], of=[x, y])
    )


def test_sensitivity_of_any_result_with_an_equality():
    """
    An equality, and a loose inequality. CasADi's own derivatives of IPOPT's solution take the loose one as tight (0.5
    instead of 0.3), since its multiplier is not zero; the equations here decide no active set.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)
    p = opti.parameter(1.5)
    opti.subject_to([x + 2 * y == p, x <= 10])
    opti.minimize(x**2 + 3 * y**2 + x * y)
    sol = assert_derivatives_match_resolves(opti, [x, y], [p])
    # With x = p - 2 y, the objective is p**2 - 3 p y + 5 y**2, so y = 0.3 p
    assert sol.sensitivity(p, of=y) == pytest.approx(0.3, rel=1e-8)


def test_sensitivity_of_any_result_with_repeated_tight_constraints():
    """Their duals split the multiplier in no unique way, but the design, and so its derivative, is unique."""
    opti = asb.Opti()
    x = opti.variable(init_guess=5)
    p = opti.parameter(2)
    opti.subject_to([x >= p, x >= p, 2 * x >= 2 * p])
    f = x**2
    opti.minimize(f)
    sol = opti.solve(verbose=False)
    assert sol.sensitivity(p, of=x) == pytest.approx(1, rel=1e-6)
    assert sol.sensitivity_to(f, of=x) == pytest.approx(0, abs=1e-6)
    with pytest.raises(TypeError):
        sol.sensitivity(p, False, x)  # ty: ignore[too-many-positional-arguments]  # On purpose: `of` is a keyword


@pytest.mark.parametrize("detect_simple_bounds", [False, True])
def test_sensitivity_of_any_result_simpleac(detect_simple_bounds):
    """Many tight inequalities, a bound with a parameter, and log-transformed variables."""
    opti, W_f, p, _ = make_simpleac()
    W, S, V = (opti._variables[i].array for i in (3, 1, 2))
    chosen = [p[name] for name in ("W_0", "Range", "V_min", "V_cruise_min", "C_Lmax")]
    sol = assert_derivatives_match_resolves(
        opti, [W, S, V, W_f], chosen, detect_simple_bounds=detect_simple_bounds
    )
    for parameter in p.values():
        assert sol.sensitivity(parameter, of=W_f) == pytest.approx(
            sol.sensitivity(parameter), rel=1e-6, abs=1e-9
        )

    ### The report, with one column for each result
    report = sol.sensitivity_report(of={"Fuel weight": W_f, "Wing area": S})
    assert report["of"] == ["Fuel weight", "Wing area"]
    for entry in report["parameters"]:
        parameter = p[entry["parameter"]]
        # Those of the objective stay as without `of`
        assert entry["sensitivity"] == sol.sensitivity(parameter)
        assert entry["normalized"] == sol.sensitivity(parameter, normalized=True)
        results = entry["of"]
        assert [results[name]["sensitivity"] for name in report["of"]] == pytest.approx(
            list(sol.sensitivity(parameter, of=[W_f, S]))
        )
        assert results["Wing area"]["normalized"] == pytest.approx(
            sol.sensitivity(parameter, of=S, normalized=True)
        )
    assert report["parameters"][0]["parameter"] == "V_min"
    text = str(report)
    assert "Fuel weight" in text and "Wing area" in text
    assert sol.sensitivity_report(of=[W_f, 2 * S])["of"] == ["W_f", "of[1]"]
    with pytest.raises(ValueError, match="same name"):
        sol.sensitivity_report(of=[W_f, W_f])


def test_sensitivity_to_an_expression():
    """
    `sensitivity_to()` gives what a parameter planted where the expression is used would give, with no change to the
    model: in the objective and in a constraint at once.
    """

    def make(planted: bool):
        opti = asb.Opti()
        V = opti.variable(init_guess=30)
        CL = opti.variable(init_guess=1)
        added = opti.parameter(0) if planted else 0
        weight = opti.parameter(8000)
        q = 0.5 * 1.225 * V**2
        drag = q * 10 * (0.03 + CL**2 / (np.pi * 8 * 0.9))
        drag_used = drag + added
        opti.subject_to([q * 10 * CL == weight, CL <= 1.0, drag_used <= 2000])
        power = drag_used * V
        opti.minimize(power)
        return opti, drag, added, power, V, CL

    opti, drag, _, power, V, CL = make(planted=False)
    sol = opti.solve(verbose=False)
    planted, drag_planted, added, power_planted, V_planted, _ = make(planted=True)
    planted_sol = planted.solve(verbose=False)

    assert sol.sensitivity_to(drag) == pytest.approx(
        planted_sol.sensitivity(added), rel=1e-6
    )
    assert sol.sensitivity_to(drag, of=[V, power]) == pytest.approx(
        planted_sol.sensitivity(added, of=[V_planted, power_planted]), rel=1e-6
    )
    # `of` sees the added drag, too
    assert sol.sensitivity_to(drag, of=drag) == pytest.approx(
        planted_sol.sensitivity(added, of=drag_planted + added), rel=1e-6, abs=1e-9
    )
    assert sol.sensitivity_to(drag, normalized=True) == pytest.approx(
        sol.sensitivity_to(drag) * sol(drag) / sol(power)
    )
    # Against solves with a drag of 1% more or less
    more, less = (
        planted.solve({added: s * 0.01 * sol(drag)}, verbose=False, tolerance=1e-12)(power_planted)
        for s in (1, -1)
    )
    assert sol.sensitivity_to(drag, normalized=True) == pytest.approx(
        (more - less) / 0.02 / sol(power), rel=1e-5
    )

    with pytest.raises(ValueError, match="not a number"):
        sol.sensitivity_to(3.0)
    with pytest.raises(ValueError, match="uses `expression`"):
        sol.sensitivity_to(V**3)  # Made after the solve
    with pytest.raises(ValueError, match="same shape"):
        planted_sol.sensitivity([added, planted.parameter(np.ones(2))])


def _beam(maximize: bool = False):
    """
    A cantilever of two segments, sized for the least depth: each segment's share of the tip deflection is a state,
    `share * depth ** 3 == c`. The deflection limit sets the root's depth, and the stress limit the tip's (1.5).
    """
    opti = asb.Opti()
    depth = opti.variable(init_guess=[2, 2], lower=0.1)
    share = opti.variable(init_guess=[1, 1])  # Of the tip deflection
    opti.subject_to(share * depth**3 == np.array([8, 1]))
    opti.subject_to(np.sum(share) <= 2, name="tip deflection")
    opti.subject_to(np.array([2, 2.25]) / depth**2 <= 1, name="stress")
    if maximize:
        opti.maximize(-np.sum(depth))
    else:
        opti.minimize(np.sum(depth))
    return opti, depth, share


@pytest.mark.parametrize("maximize", [False, True])
def test_explain_beam(maximize):
    opti, depth, share = _beam(maximize)
    sol = opti.solve(verbose=False, tolerance=1e-12)
    root = (8 / (2 - 1 / 1.5**3)) ** (1 / 3)
    assert sol(depth) == pytest.approx([root, 1.5])
    from_deflection = root**4 / (8 * 1.5**4)  # 3 * multiplier * c[1] / depth[1] ** 4, with multiplier = root ** 4 / (3 * c[0])

    report = sol.explain(depth, states=[share])
    terms = {t["term"]: t for t in report["terms"]}
    assert terms["objective"]["push"] == pytest.approx([-1, -1])
    assert terms["tip deflection"]["push"] == pytest.approx([1, from_deflection])
    assert terms["stress"]["push"] == pytest.approx([0, 1 - from_deflection], abs=1e-6)
    assert terms["depth (lower bound)"]["push"] == pytest.approx([0, 0], abs=1e-6)
    assert len(terms) == 4  # The equations of the states push nothing
    assert all(t["unique"] for t in report["terms"])
    assert report["terms"][0]["term"] == "objective"
    assert report["residual"] == pytest.approx([0, 0], abs=1e-8)
    assert report["states"] == 2 and report["elements"] == ["depth[0]", "depth[1]"]
    text = str(report)
    assert "tip deflection" in text and "+1" in text and "share * depth" not in text
    table = report.to_pandas()
    assert table.loc["stress", "depth[1]"] == pytest.approx(1 - from_deflection, abs=1e-6)

    # Elements of a variable, alone
    tip = sol.explain(depth[1], states=[share])
    assert {t["term"]: t["push"] for t in tip["terms"]}["stress"] == pytest.approx(1 - from_deflection, abs=1e-6)

    # Without states, the shares stay as they are: the equations that set them push instead
    held = {t["term"]: t["push"] for t in sol.explain(depth)["terms"]}
    assert held["tip deflection"] == pytest.approx([0, 0], abs=1e-6)
    assert sum(held.values()) == pytest.approx([0, 0], abs=1e-8)


@pytest.mark.parametrize("repeats", [1, 2])
def test_explain_tight_constraints_that_repeat_each_other(repeats):
    opti, depth, share = _beam()
    for i in range(repeats):
        opti.subject_to(depth[1] >= 1.5, name=f"stress, again {i}")
    sol = opti.solve(verbose=False, tolerance=1e-12)
    report = sol.explain(depth, states=[share])
    terms = {t["term"]: t for t in report["terms"]}
    repeated = ["stress", *(f"stress, again {i}" for i in range(repeats))]
    assert not any(terms[name]["unique"] for name in repeated)
    assert terms["tip deflection"]["unique"]  # The only tight row by depth[0]: in no null vector
    root = (8 / (2 - 1 / 1.5**3)) ** (1 / 3)
    assert sum(terms[name]["push"][1] for name in repeated) == pytest.approx(1 - root**4 / (8 * 1.5**4))
    assert "not unique" in str(report)


def test_explain_which_splits_are_unique():
    def unique(sol, x) -> dict:
        return {t["term"]: t["unique"] for t in sol.explain(x)["terms"] if t["kind"] != "objective"}

    ### Three tight rows in two dimensions: all repeat each other
    opti = asb.Opti()
    x, y = opti.variable(init_guess=2), opti.variable(init_guess=2)
    opti.subject_to(x >= 1, name="c1")
    opti.subject_to(y >= 1, name="c2")
    opti.subject_to(x + 2 * y >= 3, name="c3")
    opti.minimize(2 * x + 3 * y)
    assert unique(opti.solve(verbose=False, tolerance=1e-12), x) == {"c1": False, "c2": False, "c3": False}

    ### Nearly dependent rows, but independent: unique
    opti = asb.Opti()
    x, y, z = (opti.variable(init_guess=2) for _ in range(3))
    opti.subject_to(x >= 1, name="c1")
    opti.subject_to(y >= 1, name="c2")
    opti.subject_to(x + y + 1e-3 * z >= 2, name="c3")
    opti.minimize(2 * x + 2 * y + 1e-3 * z + z**2)
    assert all(unique(opti.solve(verbose=False, tolerance=1e-12), x).values())

    ### A tight bound of a state, repeated by a constraint of the user's
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    with opti._adding_states():
        s = opti.variable(init_guess=1, upper=3)
        opti.subject_to(s == 2 * x)
    opti.subject_to(s <= 3, name="user s max")
    opti.maximize(x)
    flags = unique(opti.solve(verbose=False), x)
    assert not flags["user s max"] and not flags["s (upper bound)"]

    ### A chain of 1000 equalities, one of them twice: only these two repeat each other
    N = 1000
    opti = asb.Opti()
    x, u = opti.variable(init_guess=np.zeros(N)), opti.variable(init_guess=np.zeros(N - 1))
    opti.subject_to(x[0] == 0, name="start")
    opti.subject_to(x[1:] - x[:-1] == 0.01 * u, name="dynamics")
    opti.subject_to(x[N // 2] - x[N // 2 - 1] == 0.01 * u[N // 2 - 1], name="dup")
    opti.subject_to(u <= 1.5, name="u max")
    opti.minimize(np.sum(u**2) + 100 * (x[-1] - 20) ** 2)
    flags = unique(opti.solve(verbose=False), x[-1])
    assert flags["start"] and not flags["dynamics"] and not flags["dup"]


def test_explain_away_from_an_optimum():
    """Where the solver stopped short, the multipliers are fitted, and the pushes are those of the optimum nearby."""
    opti, depth, share = _beam()
    converged = opti.solve(verbose=False, tolerance=1e-12).explain(depth, states=[share])
    assert converged["multipliers"] == "solver" and converged["stationarity"] is None
    expected = {t["term"]: t["push"] for t in converged["terms"]}

    opti, depth, share = _beam()
    with pytest.raises(RuntimeError, match="Maximum_Iterations_Exceeded"):
        opti.solve(verbose=False, max_iter=5)
    report = opti.explain(depth, states=[share])
    assert report["multipliers"] == "fitted" and report["stationarity"] < 1e-6
    pushes = {t["term"]: t["push"] for t in report["terms"]}
    for name in expected:
        assert pushes[name] == pytest.approx(expected[name], abs=1e-4)
    assert sum(pushes.values()) == pytest.approx(report["residual"], abs=1e-12)
    assert "Not a converged optimum (Maximum_Iterations_Exceeded)" in str(report)

    # Farther from it, before the deflection limit is near, the optimality condition can't hold, and the report says so
    opti, depth, share = _beam()
    with pytest.raises(RuntimeError, match="Maximum_Iterations_Exceeded"):
        opti.solve(verbose=False, max_iter=3)
    early = opti.explain(depth, states=[share])
    assert early["stationarity"] > 0.1
    assert abs(early["residual"][0]) > 0.1


def test_explain_errors():
    opti, depth, share = _beam()
    sol = opti.solve(verbose=False)
    with pytest.raises(ValueError, match="must be variables"):
        sol.explain(depth[0] + depth[1])
    with pytest.raises(ValueError, match="3 elements, but 2 equations"):
        sol.explain(depth[1], states=[share, depth[0]])
    with pytest.raises(ValueError, match="among the `states`"):
        sol.explain(share, states=[share])
