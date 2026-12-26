"""Measures the data of the page "How fast is the optimizer?" (optimizer_speed.csv, beside this file).

    pip install aerosandbox openmdao gpkit cvxopt
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python optimizer_speed.py rosenbrock gradient array_gradient \\
        gpkit openmdao vortex_lattice airplanes

Each word is one study, and replaces only its own rows in the CSV. "rosenbrock:BFGS" runs a single method.
All times are CPU seconds of this process, from the first line that builds the problem to the numbers of the
solution. Imports are not counted.
"""

import contextlib
import io
import json
import os
import platform
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path

import casadi as cas
import numpy as np
import pandas as pd
from scipy import optimize, sparse

import aerosandbox as asb
import aerosandbox.numpy as anp

CSV = Path(__file__).with_name("optimizer_speed.csv")
TIME_LIMIT = 30  # CPU seconds for one run
rows = []


def record(study, method, variables, **columns):
    rows.append(dict(study=study, method=method, variables=variables, **columns))
    print(rows[-1], flush=True)


def best_of_3(run):
    """CPU time of the fastest of three runs. Runs of more than a second are not repeated."""
    runs = []
    while len(runs) < 3 and sum(seconds for seconds, _ in runs) < 1:
        start = time.process_time()
        result = run()
        runs.append((time.process_time() - start, result))
    return min(runs, key=lambda run: run[0])


# --- 1. The Rosenbrock function from bad first guesses: AeroSandbox and SciPy ------------------------------------------
class TimeIsUp(Exception):
    pass


def first_guess(n, start):
    return np.random.default_rng([start, n]).uniform(-10, 10, n)


def solve_with_aerosandbox(n, start):
    opti = asb.Opti()
    x = opti.variable(init_guess=first_guess(n, start))
    opti.minimize(anp.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))
    try:
        sol = opti.solve(verbose=False, max_iter=10**9, max_runtime=TIME_LIMIT)
    except RuntimeError:
        raise TimeIsUp from None
    return sol(x), sol.stats()["iter_count"]


def sparse_hessian(x):
    """The exact second derivatives of the Rosenbrock function. SciPy's `rosen_hess` gives a full matrix."""
    diagonal = np.zeros(len(x))
    diagonal[:-1] = 1200 * x[:-1] ** 2 - 400 * x[1:] + 2
    diagonal[1:] += 200
    return sparse.diags(
        [-400 * x[:-1], diagonal, -400 * x[:-1]], [-1, 0, 1], format="csc"
    )


def scipy_solver(method, exact_gradient=False, **options):
    """SciPy's solvers with their default settings, except for the limits on iterations and what `options` says."""

    def solve(n, start):
        deadline = time.process_time() + TIME_LIMIT

        def rosenbrock(x):
            if time.process_time() > deadline:
                raise TimeIsUp
            return optimize.rosen(x)

        if method == "differential evolution":
            result = optimize.differential_evolution(
                rosenbrock,
                [(-10, 10)] * n,
                maxiter=10**9,
                rng=start,
                vectorized=True,
                updating="deferred",
            )  # one call for all candidates of a generation: about 8 times as fast
        else:
            result = optimize.minimize(
                rosenbrock,
                first_guess(n, start),
                method=method,
                jac=optimize.rosen_der if exact_gradient else None,
                hess=sparse_hessian if method == "trust-constr" else None,
                options=dict(maxiter=10**9) | options,
            )
        return result.x, result.nit

    return solve


solvers = {
    "AeroSandbox": solve_with_aerosandbox,
    "L-BFGS-B, exact gradient": scipy_solver("L-BFGS-B", True, maxfun=10**9),
    "BFGS, exact gradient": scipy_solver("BFGS", True),
    "SLSQP, exact gradient": scipy_solver("SLSQP", True, ftol=1e-9),
    "trust-constr, exact gradient": scipy_solver("trust-constr", True),
    "L-BFGS-B": scipy_solver("L-BFGS-B", maxfun=10**9),
    "BFGS": scipy_solver("BFGS"),
    "SLSQP": scipy_solver("SLSQP", ftol=1e-9),
    "Nelder-Mead": scipy_solver("Nelder-Mead", maxfev=10**9, adaptive=True),
    "Differential evolution": scipy_solver("differential evolution"),
}


def study_rosenbrock(only=None):
    for method, solve in solvers.items():
        if only and method != only:
            continue
        solve(5, 0)  # the first call loads code, and is not measured
        for n in [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]:
            spent, too_slow = 0, 0
            for start in range(
                10
            ):  # 10 first guesses. Slow sizes get as many as fit into 30 s, but at least 3
                try:
                    seconds, (x, iterations) = best_of_3(lambda: solve(n, start))
                except TimeIsUp:
                    seconds, iterations, result = TIME_LIMIT, None, "time limit"
                    too_slow += 1
                else:
                    if np.max(np.abs(x - 1)) < 0.01:
                        result = "optimum"
                    elif np.max(np.abs(optimize.rosen_der(x))) < 0.1:
                        result = "local optimum"
                    else:
                        result = "stopped early"
                record(
                    "rosenbrock",
                    method,
                    n,
                    start=start,
                    result=result,
                    seconds=seconds,
                    iterations=iterations,
                )
                spent += seconds
                if too_slow == 2 or (start >= 2 and spent > 30):
                    break
            if too_slow == 2:  # larger sizes take even longer
                break
        save()


# --- 2. What a gradient and a Hessian cost, counted in evaluations of the function -------------------------------------
def study_gradient():
    for n in [100, 1000, 5000]:
        x = cas.MX.sym("x", n)
        f = cas.sum1(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)
        hessian, gradient = cas.hessian(f, x)
        for start in range(5):
            seconds = {}
            for name, expression in {
                "function": f,
                "gradient": gradient,
                "hessian": hessian,
            }.items():
                # A call from Python takes 10 microseconds, longer than this function. With buffers, it takes almost none
                buffer, call = cas.Function(name, [x], [expression]).buffer()
                point, output = first_guess(n, start), np.zeros(expression.nnz())
                buffer.set_arg(0, memoryview(point))
                buffer.set_res(0, memoryview(output))
                times = []
                for _ in range(5):
                    begin = time.process_time()
                    for _ in range(500):
                        call()
                    times.append((time.process_time() - begin) / 500)
                seconds[name] = min(times)
                record("gradient", name, n, start=start, seconds=seconds[name],
                       ratio=seconds[name] / seconds["function"], nonzeros=expression.nnz())  # fmt: skip


def study_array_gradient():
    """L-BFGS-B, if its finite differences take one call with an array of points, instead of n calls."""

    def gradient(x):
        step = 1.5e-8 * np.maximum(1, np.abs(x))
        return (optimize.rosen(x[:, None] + np.diag(step)) - optimize.rosen(x)) / step

    for start in range(5):
        seconds, result = best_of_3(
            lambda: optimize.minimize(optimize.rosen, first_guess(200, start), jac=gradient, method="L-BFGS-B",
                                      options=dict(maxiter=10**9, maxfun=10**9))
        )  # fmt: skip
        record("array_gradient", "L-BFGS-B", 200, start=start, seconds=seconds, iterations=result.nit,
               result="optimum" if np.max(np.abs(result.x - 1)) < 0.01 else "local optimum")  # fmt: skip


# --- 3a. A cantilever beam as a geometric program: the example "Simple Beam" of GPkit's documentation ------------------
LENGTH, STIFFNESS, LOAD, SMALL = (
    6,
    1.1e4,
    110,
    1e-6,
)  # [m], [N m^2], [N/m], and what stands for zero in a GP


def beam_gpkit(n):
    from gpkit import Model, Variable, VectorVariable

    dx = Variable("dx", LENGTH / (n - 1), "m")
    EI = Variable("EI", STIFFNESS, "N*m^2")
    q = VectorVariable(n, "q", LOAD * np.ones(n), "N/m")
    V = VectorVariable(n, "V", "N")
    M = VectorVariable(n, "M", "N*m")
    th = VectorVariable(n, "th", "-")
    w = VectorVariable(n, "w", "m")
    model = Model(
        w[-1],
        [
            V[-1] >= SMALL * V[-1].units,
            M[-1] >= SMALL * M[-1].units,
            th[0] >= SMALL,
            w[0] >= SMALL * w[0].units,
            V[:-1] >= V[1:] + 0.5 * dx * (q[:-1] + q[1:]),
            M[:-1] >= M[1:] + 0.5 * dx * (V[:-1] + V[1:]),
            th[1:] >= th[:-1] + 0.5 * dx * (M[1:] + M[:-1]) / EI,
            w[1:] >= w[:-1] + 0.5 * dx * (th[1:] + th[:-1]),
        ],
    )
    start = time.process_time()
    sol = model.solve("cvxopt", verbosity=0)
    return sol(w[-1]).to("m").magnitude, time.process_time() - start


def beam_as_geometric_program(n):
    """The same variables and inequalities as in GPkit, in AeroSandbox."""
    dx = LENGTH / (n - 1)
    opti = asb.Opti()
    V, M, th, w = [
        opti.variable(init_guess=np.ones(n), log_transform=True) for _ in range(4)
    ]
    opti.subject_to(
        [
            anp.log(V[:-1]) >= anp.log(V[1:] + dx * LOAD),
            anp.log(M[:-1]) >= anp.log(M[1:] + 0.5 * dx * (V[:-1] + V[1:])),
            anp.log(th[1:])
            >= anp.log(th[:-1] + 0.5 * dx * (M[1:] + M[:-1]) / STIFFNESS),
            anp.log(w[1:]) >= anp.log(w[:-1] + 0.5 * dx * (th[1:] + th[:-1])),
            anp.log(V[-1]) >= np.log(SMALL),
            anp.log(M[-1]) >= np.log(SMALL),
            anp.log(th[0]) >= np.log(SMALL),
            anp.log(w[0]) >= np.log(SMALL),
        ]
    )
    opti.minimize(anp.log(w[-1]))
    sol = opti.solve(verbose=False)
    return sol(w[-1]), None


# --- 3b. The thickness of a cantilever beam for least compliance: the example that comes with OpenMDAO ----------------
MODULUS = 1e5  # Scales the compliance to 0.24. With 1, as in the original, OpenMDAO needs 7 times as many iterations


def beam_openmdao(n):
    import openmdao.api as om
    from openmdao.test_suite.test_examples.beam_optimization.beam_group import BeamGroup

    problem = om.Problem(
        model=BeamGroup(E=MODULUS, L=1.0, b=0.1, volume=0.01, num_elements=n)
    )
    problem.driver = om.ScipyOptimizeDriver(
        optimizer="SLSQP", tol=1e-9, disp=False, maxiter=10**6
    )
    problem.setup()
    start = time.process_time()
    problem.run_driver()
    return problem["compliance_comp.compliance"].item(), time.process_time() - start


def beam_thickness(n):
    """The same finite elements in AeroSandbox. Moment, slope, and deflection are variables, too, and the equations of
    the beam are constraints. OpenMDAO solves these inside the model, and its optimizer sees only the thickness h."""
    dx, width, volume = 1 / n, 0.1, 0.01
    opti = asb.Opti()
    h = opti.variable(
        init_guess=np.ones(n), lower_bound=1e-2, upper_bound=10
    )  # OpenMDAO starts at 1, too
    M = opti.variable(init_guess=np.zeros(n + 1))
    th = opti.variable(init_guess=np.zeros(n + 1))
    w = opti.variable(init_guess=np.zeros(n + 1))
    EI = MODULUS * width * h**3 / 12
    opti.subject_to(
        [
            M[:-1] == M[1:] + dx,
            th[1:] == th[:-1] + dx * (M[:-1] + M[1:]) / 2 / EI,
            w[1:] == w[:-1] + dx * th[:-1] + dx**2 * (2 * M[:-1] + M[1:]) / 6 / EI,
            M[-1] == 0,
            th[0] == 0,
            w[0] == 0,
            anp.mean(h) * width == volume,
        ]
    )
    opti.minimize(w[-1])
    sol = opti.solve(verbose=False)
    return sol(w[-1]), None


def study_sizes(study, solvers, sizes):
    for method, solve in solvers.items():
        solve(sizes[0])  # the first call loads code, and is not measured
        for n in sizes:
            seconds, (objective, solver_seconds) = best_of_3(lambda: solve(n))
            record(
                study,
                method,
                n,
                seconds=seconds,
                solver_seconds=solver_seconds,
                objective=objective,
            )
            if seconds > TIME_LIMIT / 3:
                break


def study_gpkit():
    solvers = {"GPkit": beam_gpkit, "AeroSandbox": beam_as_geometric_program}
    study_sizes("gpkit", solvers, [10, 20, 50, 100, 200, 500, 1000, 2000, 5000])


def study_openmdao():
    solvers = {"OpenMDAO": beam_openmdao, "AeroSandbox": beam_thickness}
    study_sizes("openmdao", solvers, [10, 20, 50, 100, 200, 500, 1000])


# --- 3c. The twist of a wing, with a vortex lattice inside the optimization ------------------------------------------
def wing_with_vortex_lattice(panels):
    opti = asb.Opti()
    y = np.linspace(0, 5, 6)  # [m]
    twist = opti.variable(
        init_guess=np.zeros(6), lower_bound=-10, upper_bound=10
    )  # [deg]
    alpha = opti.variable(init_guess=5, lower_bound=-5, upper_bound=15)  # [deg]
    sections = [
        asb.WingXSec(
            xyz_le=[0, y[i], 0],
            chord=1 - 0.1 * y[i],
            twist_deg=twist[i],
            airfoil=asb.Airfoil("naca2412"),
        )
        for i in range(6)
    ]
    aero = asb.VortexLatticeMethod(
        airplane=asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=sections)]),
        op_point=asb.OperatingPoint(velocity=20, alpha_deg=alpha),
        spanwise_resolution=panels // 40,  # for each of 10 parts of the span
        chordwise_resolution=4,
    ).run()
    opti.subject_to([twist[0] == 0, aero["CL"] == 0.5])
    opti.minimize(100 * aero["CD"])
    sol = opti.solve(verbose=False)
    return sol(aero["CD"]), None


def study_vortex_lattice():
    study_sizes(
        "vortex_lattice", {"AeroSandbox": wing_with_vortex_lattice}, [40, 80, 120, 160]
    )


# --- 4. Real problems from the examples and tutorials ------------------------------------------------------------------
EXAMPLES = Path(asb.__file__).parent / ".agents/skills/aerosandbox/examples"
REPOSITORY = Path(os.environ.get("REPOSITORY", Path(__file__).parents[2]))
airplanes = {
    "aircraft sizing": REPOSITORY / "tutorial/aircraft-sizing.ipynb",
    "electric UAV": EXAMPLES / "size_electric_uav.py",
    "camera airplane": REPOSITORY / "tutorial/from-idea-to-cad.ipynb",
    "airfoil": REPOSITORY / "tutorial/airfoil-shape-optimization.ipynb",
    "solar airplane": REPOSITORY / "docs/examples/solar-uav-sizing.qmd",
    "climb": EXAMPLES / "minimum_time_climb.py",
    "engine failure": REPOSITORY / "tutorial/engine-failure-after-takeoff.ipynb",
    "wingsuit": REPOSITORY / "tutorial/wingsuit-descent.ipynb",
}


class Solved(Exception):
    pass


class WatchedOpti(asb.Opti):
    """Stops the script after its first solve, and keeps the CPU time since `asb.Opti()`."""

    def __init__(self, *args, **kwargs):
        self.start = time.process_time()
        super().__init__(*args, **kwargs)

    def solve(self, *args, **kwargs):
        built = time.process_time()
        sol = super().solve(*args, **kwargs)
        end = time.process_time()
        raise Solved(
            end - self.start, end - built, self.nx, self.ng, sol.stats()["iter_count"]
        )


def code_of(page):
    """The Python code of a script, a notebook, or a Quarto page."""
    text = page.read_text()
    if page.suffix == ".ipynb":
        text = "\n".join(
            "".join(cell["source"])
            for cell in json.loads(text)["cells"]
            if cell["cell_type"] == "code"
        )
    elif page.suffix == ".qmd":
        text = "\n".join(
            re.findall(r"^```{python}\n(.*?)^```", text, flags=re.DOTALL | re.MULTILINE)
        )
    return re.sub(r"^[%!].*|^import _common.*", "", text, flags=re.MULTILINE)


def first_solve(page):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.chdir(page.parent):
        try:
            exec(compile(code_of(page), page.name, "exec"), {"__name__": "example"})
        except Solved as solved:
            return solved.args


def study_airplanes():
    asb.Opti = WatchedOpti
    for name, page in airplanes.items():
        runs = [first_solve(page) for _ in range(3)]
        seconds, solver_seconds, variables, constraints, iterations = min(runs)
        record("airplanes", name, variables, constraints=constraints, iterations=iterations, seconds=seconds,
               solver_seconds=solver_seconds, note=page.name)  # fmt: skip


def save():
    """Replace the rows of the studies and methods that ran, and keep the others."""
    new = pd.DataFrame(rows)
    if CSV.exists():
        old = pd.read_csv(CSV)
        ran = set(zip(new["study"], new["method"]))
        new = pd.concat(
            [old[[row not in ran for row in zip(old["study"], old["method"])]], new]
        )
    new.to_csv(CSV, index=False, float_format="%.9g")


if __name__ == "__main__":
    for package in [
        "aerosandbox",
        "casadi",
        "scipy",
        "numpy",
        "openmdao",
        "gpkit",
        "cvxopt",
    ]:
        record("versions", package, None, note=version(package))
    record("versions", "python", None, note=platform.python_version())
    for word in sys.argv[1:]:
        study, *only = word.split(":")
        globals()[f"study_{study}"](*only)
        save()
