"""
A user's code with the type aliases of `aerosandbox.numpy` in its annotations. The job "Types" of CI checks it with ty
and with pyright, so that both take these names, also as `asb.numpy.Scalar`. (Not a test of pytest: nothing to run.)
Pyright checks it as strict users do, for unknown types, too.
"""
# pyright: reportUnknownMemberType=true, reportUnknownArgumentType=true, reportUnknownVariableType=true
# pyright: reportUnknownParameterType=true, reportUnknownLambdaType=true

from typing import Any, assert_type

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Scalar, Unsolved


def lift(density: np.Scalar, velocity: np.Vectorizable, area: np.Array, CL: Scalar) -> np.Array:
    return 0.5 * density * velocity**2 * area * CL


def mean(x: np.ArrayLike, point: np.PointLike, v: np.Vector, w: np.VectorLike) -> asb.numpy.Scalar:
    return np.mean(np.asarray(x)) + np.sum(np.asarray(point)) * 0


def scaled(x: np.ConcreteArray, factor: np.ConcreteScalar) -> np.ConcreteArray:
    return x * factor


print(lift(1.225, np.linspace(10, 20, 3), np.ones(3), 0.5), mean([1, 2], [0, 0, 0], np.zeros(3), [1.0]))
print(scaled(np.ones(2), 2), np.spacing(1.0), np.array([1.0]))


def calls_that_types_take(airplane: asb.Airplane, x_data: np.ndarray, y_data: np.ndarray) -> None:
    """Correct calls of a user, which the types of AeroSandbox must take (never run)."""
    import aerosandbox.manufacturing as mfg

    sheet = airplane.draw_three_view(show=False)
    isometric = airplane.draw_three_view(style="3d", show=False)[1, 1]
    def squared(x: float) -> float:
        return x**2

    wrapped = asb.black_box(squared)
    print(sheet.ax, isometric, wrapped(3.0), wrapped.sparsity)
    fit = asb.FittedModel(
        model=lambda x, p: p["a"] * x, x_data=x_data, y_data=y_data,
        parameter_guesses={"a": 1.0}, parameter_bounds={"a": (0, None)},
    )
    print(fit(2.0), np.blend(np.linspace(-1, 1, 3), 1.0, 0.0), np.softplus(np.ones(2)))
    mfg.jigs.for_structure(airplane, "Wing", cradles_at=np.linspace(0.1, 0.9, 3))
    opti = asb.Opti()
    span, mass = opti.variable(init_guess=1), opti.variable(init_guess=2)
    opti.minimize(span + mass)
    analysis = asb.AirfoilInviscid(asb.Airfoil("naca0012"), asb.OperatingPoint(velocity=1), opti=opti)
    sol = opti.solve(verbose=False)
    per_span, per_mass = sol.sensitivity_to(span, of=[span, mass])
    aero = asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=10)).run()
    print(analysis, per_span + per_mass, aero["D"] / 2, aero["CL"][0] ** 2)


def expressions_of_variables(opti: asb.Opti) -> None:
    """What operators, functions, indexing and methods of unknowns give: unknowns again, which editors complete."""
    x, y, a = opti.variable(init_guess=1), opti.variable(init_guess=np.ones(3)), np.linspace(0, 1, 3)
    assert_type(x + 1, Unsolved)
    assert_type(1.0 + x, Unsolved)
    # (With a NumPy array in front, as `a + x`, NumPy's stubs decide: 2.6 says `Unsolved`, 2.4 an array)
    assert_type(x + a, Unsolved)
    assert_type(x - y, Unsolved)
    assert_type(2 - x, Unsolved)
    assert_type(2 * x, Unsolved)
    assert_type(x * a, Unsolved)
    assert_type(x / 2, Unsolved)
    assert_type(2 / x, Unsolved)
    assert_type(x // 2, Unsolved)
    assert_type(x % 2, Unsolved)
    assert_type(x**2, Unsolved)
    assert_type(2**x, Unsolved)
    assert_type(y @ a, Unsolved)
    assert_type(-x, Unsolved)
    assert_type(abs(x), Unsolved)
    # A comparison is an array of unknown booleans, which `subject_to()` takes as a constraint
    assert_type(x > 0, Unsolved)
    assert_type(0 <= x, Unsolved)
    assert_type(x == y, Unsolved)
    assert_type(opti.subject_to(x >= a), Unsolved | None)
    assert_type(opti.subject_to([x <= 2, y != 0]), list[Any])
    assert_type(opti.subject_to({"positive": x > 0}), dict[str, Any])
    opti.minimize(x**2 + np.sum(y**2))
    assert_type(np.sin(x), Unsolved)
    assert_type(np.where(x > 0, x, 0), Unsolved)
    assert_type(np.stack([x, x]), Unsolved)
    assert_type(np.array([x, 0.0]), Unsolved)
    assert_type(np.array([[x, 0.0], [0.0, x]]), Unsolved)
    assert_type(y[0], Unsolved)
    assert_type(y.sum(), Unsolved)
    assert_type(y.T, Unsolved)
    assert_type(y.reshape(3, 1), Unsolved)
    assert_type(y.shape, tuple[int, ...])
    sol = opti.solve(verbose=False)
    print(sol(x) + 1, sol.value(y))
