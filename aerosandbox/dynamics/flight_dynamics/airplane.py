import functools
import warnings
from itertools import combinations

import numpy as onp

from aerosandbox._callers import _user_stacklevel
from aerosandbox.geometry.airplane import Airplane
from aerosandbox.library.aerodynamics.inviscid import CL_over_Cl
from aerosandbox.performance import OperatingPoint
from aerosandbox.weights import MassProperties
import aerosandbox.numpy as np
from aerosandbox.numpy._dispatch import _precision, check_at_solution, hold
from aerosandbox.numpy.typing import Vectorizable


def _linearized_dynamics(
    airplane: Airplane,
    op_point: OperatingPoint,
    mass_props: MassProperties,
    aero: dict[str, Vectorizable],
    g: float,
) -> tuple[list[list[Vectorizable]], list[list[Vectorizable]]]:
    """
    Compute the entries of the matrices that `get_linearized_dynamics()` returns.

    The entries are kept as nested lists, so that each one may be an array (vectorized operating
    points) or a variable of an optimization.
    """
    mass_props._check_that_it_has_inertia()
    if not all(key in aero for key in ("CLu", "CDu", "Cmu")):
        _warn_without_speed_derivatives()

    S = airplane.s_ref
    c = airplane.c_ref
    b = airplane.b_ref
    V = op_point.velocity
    check_at_solution(_turns, op_point.p, op_point.q, op_point.r, V, b)
    QS = op_point.dynamic_pressure() * S
    m = mass_props.mass

    ##### Longitudinal
    CL = aero["CL"]
    CD = aero["CD"]
    AR = b**2 / S
    if "CLa" in aero:
        CLa = aero["CLa"]
    else:
        CLa = (
            2
            * np.pi
            * CL_over_Cl(
                aspect_ratio=AR, mach=op_point.mach(), Cl_is_compressible=False
            )
        )
    CDa = aero["CDa"] if "CDa" in aero else 2 * CL * CLa / (np.pi * AR)

    force = QS / m / V  # Of a velocity derivative of a force [1/sec]
    moment = QS * c / mass_props.Iyy / V  # Of a velocity derivative of a moment
    c_hat = c / 2  # From a q_hat (or alphadot_hat) derivative to a q (or w_dot) one

    X_u = -force * (2 * CD + aero.get("CDu", 0))
    X_w = force * (CL - CDa)
    X_q = -force * c_hat * aero.get("CDq", 0)
    Z_u = -force * (2 * CL + aero.get("CLu", 0))
    Z_w = -force * (CLa + CD)
    Z_q = -force * c_hat * aero.get("CLq", 0)
    Z_wdot = -force * c_hat / V * aero.get("CLadot", 0)
    M_u = moment * (2 * aero.get("Cm", 0) + aero.get("Cmu", 0))
    M_w = moment * aero["Cma"]
    M_q = moment * c_hat * aero["Cmq"]
    M_wdot = moment * c_hat / V * aero.get("Cmadot", 0)

    # Solve the z-force equation for w_dot, then substitute into the pitching moment equation.
    w_dot = [Z_u / (1 - Z_wdot), Z_w / (1 - Z_wdot), (V + Z_q) / (1 - Z_wdot)]
    q_dot = [M_i + M_wdot * w_dot_i for M_i, w_dot_i in zip([M_u, M_w, M_q], w_dot)]

    A_longitudinal = [
        [X_u, X_w, X_q, -g],
        [*w_dot, 0],
        [*q_dot, 0],
        [0, 0, 1, 0],
    ]

    ##### Lateral
    force = QS / m
    b_hat = b / (2 * V)
    CYb = (
        aero["CYb"] - CD
    )  # From wind axes to stability axes, where drag has a y-component

    # Derivatives with respect to v, p, and r, still about body axes
    CY = [CYb / V, b_hat * aero.get("CYp", 0), b_hat * aero["CYr"]]
    Cl = [aero["Clb"] / V, b_hat * aero["Clp"], b_hat * aero["Clr"]]
    Cn = [aero["Cnb"] / V, b_hat * aero.get("Cnp", 0), b_hat * aero["Cnr"]]

    # Rotate the rates, and then the moments, from body axes to stability axes
    ca, sa = np.cosd(op_point.alpha_deg), np.sind(op_point.alpha_deg)
    CY, Cl, Cn = [
        [D_v, ca * D_p + sa * D_r, ca * D_r - sa * D_p]
        for D_v, D_p, D_r in (CY, Cl, Cn)
    ]
    Cl, Cn = (
        [ca * Cl_i + sa * Cn_i for Cl_i, Cn_i in zip(Cl, Cn)],
        [ca * Cn_i - sa * Cl_i for Cl_i, Cn_i in zip(Cl, Cn)],
    )

    # Rotate the inertia tensor in the same way. (It is the same in geometry axes as in body
    # axes, since these differ by a half turn about the y-axis.)
    Ixx = mass_props.Ixx * ca**2 + mass_props.Izz * sa**2 + 2 * mass_props.Ixz * ca * sa
    Izz = mass_props.Ixx * sa**2 + mass_props.Izz * ca**2 - 2 * mass_props.Ixz * ca * sa
    Ixz = (mass_props.Izz - mass_props.Ixx) * ca * sa + mass_props.Ixz * (ca**2 - sa**2)
    inertia_scale = QS * b / (Ixx * Izz - Ixz**2)

    A_lateral = [
        [force * CY[0], force * CY[1], force * CY[2] - V, g],
        [*[inertia_scale * (Izz * Cl_i - Ixz * Cn_i) for Cl_i, Cn_i in zip(Cl, Cn)], 0],
        [*[inertia_scale * (Ixx * Cn_i - Ixz * Cl_i) for Cl_i, Cn_i in zip(Cl, Cn)], 0],
        [0, 1, 0, 0],
    ]

    # The op_point of a `Trim` knows its flight path angle: there, warn where the terms of its climb, theta_0 in stability
    # axes (Etkin and Reid, "Dynamics of Flight", 3rd ed., 1996, eqs. 4.9,18 and 4.9,19), give the spiral or a longitudinal
    # mode another sign
    of_trim = op_point._of_trim()
    kept = 0.0 if of_trim is None else of_trim.flight_path_angle_deg  # (Of a level trim, 0: nothing to check, at no cost)
    angle = op_point._get_flight_path_angle_deg() if np.library_of(kept) is not None or onp.any(kept) else None
    if angle is not None:
        cos, sin = np.cosd(angle), np.sind(angle)
        w_dot_theta = -g * sin / (1 - Z_wdot)
        climb_longitudinal = [
            [X_u, X_w, X_q, -g * cos],
            [*w_dot, w_dot_theta],
            [*q_dot, M_wdot * w_dot_theta],
            [0, 0, 1, 0],
        ]
        climb_lateral = [[*A_lateral[0][:3], g * cos], A_lateral[1], A_lateral[2], [0, 1, np.tand(angle), 0]]
        check_at_solution(
            _climbs,
            angle,
            *[_determinant(A) for A in (A_longitudinal, climb_longitudinal, A_lateral, climb_lateral)],
        )

    return A_longitudinal, A_lateral


def _warn_without_speed_derivatives() -> None:
    """Warn that the `aero` of the equations of level flight has no derivatives by the speed (see `get_modes()`)."""
    warnings.warn(
        '`aero` has no "CLu", "CDu" or "Cmu", so the modes take the coefficients as fixed when the speed changes. At low '
        "Reynolds numbers and near Mach 1 they are not, and the phugoid can be several times off: for an airplane of "
        "1.5 kg at 15 m/s, 3.8 times too fast. Use `run_with_stability_derivatives(u=True)`, or `trim.linearize().modes()`, "
        "which has them, holds in climbs, and counts the added mass of the air. (AVL gives none: take them from another "
        "analysis, or give them as 0 to leave them out.)",
        stacklevel=_user_stacklevel(),
    )


def _turns(p, q, r, velocity, span) -> str | None:
    """
    The warning of the equations for straight flight where the operating point turns, faster than its rounding: where the
    largest of the rates p, q, r, times b / (2 V), is above sqrt(eps). None if it does not.
    """
    values = [onp.asarray(x, float) for x in (p, q, r)]
    rates = onp.max(onp.abs(onp.stack(onp.broadcast_arrays(*values))), axis=0)
    with onp.errstate(divide="ignore", invalid="ignore"):
        turns = rates * onp.asarray(span, float) / (2 * onp.asarray(velocity, float)) > _precision(p, q, r) ** 0.5
    if not onp.any(turns):
        return None
    rate = float(onp.max(onp.broadcast_to(rates, onp.shape(turns))[turns]))
    return (
        f"The op_point turns: its rates p, q, r reach {rate:.3g} rad/s. `get_modes()`, `get_linearized_dynamics()` and "
        "`get_characteristic_polynomials()` are for straight and level flight, so their modes are wrong here. For a "
        "`Trim`, use `trim.linearize().modes()`, which holds in turns and climbs."
    )


def _determinant(A: list[list[Vectorizable]]) -> Vectorizable:
    """
    The determinant of a square matrix of nested lists (for a size of 4, the last coefficient a0 of its characteristic
    polynomial), by its minors along its last row, skipping the entries that are the integer 0.
    """
    if len(A) == 1:
        return A[0][0]
    return sum(
        (-1) ** (len(A) - 1 + j) * x * _determinant([row[:j] + row[j + 1 :] for row in A[:-1]])
        for j, x in enumerate(A[-1])
        if not (type(x) is int and x == 0)
    )


def _climbs(angle_deg, *a0) -> str | None:
    """
    The warning of the equations for level flight where those of the op_point's `Trim`, which climbs or descends at
    `angle_deg`, give the last coefficient of a characteristic polynomial another sign: `a0` are those of the longitudinal
    polynomial of level flight and of the climb, then those of the lateral one. (Below zero, an odd number of real
    eigenvalues grow, such as the spiral's.) None where their signs are the same.
    """
    angle, *a0 = onp.broadcast_arrays(*[onp.asarray(x, float) for x in (angle_deg, *a0)])
    longitudinal, lateral = (a0[0] < 0) != (a0[1] < 0), (a0[2] < 0) != (a0[3] < 0)
    wrong = longitudinal | lateral
    if not onp.any(wrong):
        return None
    i = tuple(onp.argwhere(wrong)[0])
    if lateral[i]:
        what = "the spiral " + (
            "diverges, where they say that it dies out" if a0[3][i] < 0 else "dies out, where they say that it diverges"
        )
    elif a0[1][i] < 0:
        what = "a longitudinal mode diverges without oscillating, where they say that none does"
    else:
        what = "no longitudinal mode diverges without oscillating, where they say that one does"
    where = "" if wrong.size == 1 else f" (at {onp.sum(wrong)} of its {wrong.size} points; the first)"
    climbs = angle[i] > 0
    return (
        f"The op_point is that of a `Trim`{where} that {'climbs' if climbs else 'descends'} at {abs(angle[i]):.3g}°, and "
        "`get_modes()`, `get_linearized_dynamics()` and `get_characteristic_polynomials()` have the equations of level "
        f"flight: with those of the {'climb' if climbs else 'descent'}, {what}. Use `trim.linearize().modes()`, which "
        "holds in climbs and descents."
    )


def get_linearized_dynamics(
    airplane: Airplane,
    op_point: OperatingPoint,
    mass_props: MassProperties,
    aero: dict[str, Vectorizable],
    g: float = 9.81,
) -> dict[str, np.ndarray]:
    """
    Linearize the rigid-body equations of motion of an aircraft about steady, level, wings-level
    flight.

    Gives the system matrices A in d(state)/dt = A @ state, where the state is a small
    perturbation from the steady flight condition. `get_modes()` gives their eigenvalues.

    The equations are those of Etkin and Reid, "Dynamics of Flight: Stability and Control", 3rd
    ed., Wiley, 1996, Eqs. 4.9,18 and 4.9,19, for a level flight path and stability axes (the
    x-axis points along the undisturbed flight path, the y-axis out the right wing, and the
    z-axis down). Thrust stays constant and turns with the airplane; off the center of gravity, the
    air's "Cm" balances its moment, and grows with the dynamic pressure as the speed does. Altitude
    (i.e., density) and heading are not states, since they hardly affect the other modes.

    These equations are for level flight. In a climb or a descent, they can give the wrong sign of
    the spiral: for a light airplane that climbs at 6 degrees, a spiral that is stable where it
    diverges. In a turn, they warn. For an airplane in trim, use `trim.linearize()`, which holds in
    climbs, glides, and turns, and with a thrust line off the center of gravity.

    The mass of the air that moves with the airplane, its added mass (`asb.added_mass()`), is left
    out (derivatives from measurements can hold it already). It slows the roll subsidence: by 11% for a light airplane
    of 635 kg, and nearly threefold for a glider of 67 g; and the light airplane's short period oscillates 13% more
    slowly. `trim.linearize()` counts it.

    Parameters
    ----------
    airplane : Airplane
        The airplane to analyze. Its reference quantities (`s_ref`, `c_ref`, `b_ref`) are used.
    op_point : OperatingPoint
        The trim operating point. Its velocity, atmosphere, and angle of attack are used.
    mass_props : MassProperties
        The aircraft's mass properties, in geometry axes. Its `mass`, `Ixx`, `Iyy`, `Izz`, and
        `Ixz` are used. (Note the sign convention for `Ixz` in the `MassProperties` docstring.)
    aero : dict[str, Vectorizable]
        A dictionary of the aircraft's nondimensional aerodynamic coefficients and stability
        derivatives at trim, about the center of gravity.

        A dictionary in this format is returned by, e.g.,
        `asb.AeroBuildup(...).run_with_stability_derivatives(u=True)`. (Make sure that the
        `xyz_ref` of the analysis is the center of gravity, `mass_props.xyz_cg`.)

        Angle derivatives are with respect to radians; rate derivatives are with respect to the
        nondimensionalized rates (e.g., p_hat = p * b / (2 * V), q_hat = q * c / (2 * V)).

        Required keys:

        * "CL": lift coefficient
        * "CD": drag coefficient
        * "Cma": d(Cm)/d(alpha)
        * "Cmq": d(Cm)/d(q_hat)
        * "CYb": d(CY)/d(beta)
        * "CYr": d(CY)/d(r_hat)
        * "Clb": d(Cl)/d(beta)
        * "Clp": d(Cl)/d(p_hat)
        * "Clr": d(Cl)/d(r_hat)
        * "Cnb": d(Cn)/d(beta)
        * "Cnr": d(Cn)/d(r_hat)

        Optional keys, which AeroSandbox's 3D aerodynamics analyses return as well:

        * "CLa": d(CL)/d(alpha). Without it, the lift slope is estimated from the aspect ratio.
        * "CDa": d(CD)/d(alpha). Without it, that of an elliptically loaded wing is used.
        * "CLq", "CDq": d(CL)/d(q_hat), d(CD)/d(q_hat). Zero if not given.
        * "CYp", "Cnp": d(CY)/d(p_hat), d(Cn)/d(p_hat). Zero if not given.
        * "CLu", "CDu", "Cmu", with `run_with_stability_derivatives(u=True)`: derivatives with
          respect to u / V at a fixed angle of attack, atmosphere and rates: the Mach number times
          the derivative with respect to it, plus the Reynolds number times the derivative with
          respect to that. Zero if not given, with a warning: at low Reynolds numbers and near
          Mach 1, the phugoid can then be several times off.
        * "Cm": the pitching moment coefficient, which grows with the dynamic pressure when the
          speed does, as "CL" and "CD" do in the forces: 2 * "Cm" + "Cmu" is the moment's
          derivative by u / V. Zero if not given, as in a trim with the thrust through the
          center of gravity.

        Optional keys, which they do not return (zero if not given):

        * "CLadot", "Cmadot": derivatives with respect to d(alpha)/dt * c / (2 * V), from the
          time that the wing's downwash takes to reach the tail.

        As in AeroSandbox's analyses, "CL", "CD", and "CY" are in wind axes, and "Cl", "Cn",
        p, and r are in body axes. To use data in stability axes (e.g., from a textbook), set the
        angle of attack of `op_point` to zero, give the inertias in stability axes too, and add
        "CD" to "CYb".
    g : float
        Gravitational acceleration. [m/s^2]

    Returns
    -------
    dict[str, np.ndarray]
        A dictionary with two 4x4 matrices, in stability axes:

        * "A_longitudinal", for the state [u, w, q, theta]: forward velocity [m/s], downward
          velocity [m/s] (u and w are perturbations; w / V is that of the angle of attack),
          pitch rate [rad/s], and pitch angle [rad].
        * "A_lateral", for the state [v, p, r, phi]: velocity to the right [m/s] (v / V is the
          sideslip angle), roll rate [rad/s], yaw rate [rad/s], and bank angle [rad].

        For a batch, such as speeds of shape (3,) and masses of shape (2, 1), each matrix has the shape of the
        batch, then (4, 4): here (2, 3, 4, 4). A batch of one keeps its axis: (1, 4, 4).

    Examples
    --------
    >>> aero = asb.AeroBuildup(
    >>>     airplane=airplane, op_point=op_point, xyz_ref=mass_props.xyz_cg
    >>> ).run_with_stability_derivatives(u=True)
    >>> dynamics = get_linearized_dynamics(airplane, op_point, mass_props, aero)
    >>> np.linalg.eigvals(dynamics["A_longitudinal"])  # The phugoid and the short period
    """

    def to_matrix(rows):
        entries = [entry for row in rows for entry in row]
        matrix = np.stack(np.broadcast_arrays(*entries), axis=-1)
        return np.reshape(matrix, np.shape(matrix)[:-1] + (4, 4))  # The batch first

    A_longitudinal, A_lateral = _linearized_dynamics(
        airplane, op_point, mass_props, aero, g
    )
    return {
        "A_longitudinal": to_matrix(A_longitudinal),
        "A_lateral": to_matrix(A_lateral),
    }


def get_characteristic_polynomials(
    airplane: Airplane,
    op_point: OperatingPoint,
    mass_props: MassProperties,
    aero: dict[str, Vectorizable],
    *,
    g: float = 9.81,
) -> dict[str, np.ndarray]:
    """
    Give the characteristic polynomials det(s * I - A) of the matrices of `get_linearized_dynamics()`, whose roots are
    the eigenvalues that `get_modes()` names: for constraints on the modes in an optimization that hold where modes
    merge, too.

    The coefficients are sums of products of the entries of the matrices, so they are smooth (C-infinity) functions of
    the inputs everywhere, and finite. The eigenvalues are not: where two of them merge, their derivatives are
    infinite, and where the optimizer merges two eigenvalues of different modes, the modes of `get_modes()` are NaN.

    Like `get_modes()`, these are for level flight, and can give the wrong sign of the spiral in a climb. For an
    airplane in trim, use `trim.linearize().characteristic_polynomial()`, which holds in climbs and turns.

    Parameters
    ----------
    airplane, op_point, mass_props, aero, g
        As for `get_modes()`.

    Returns
    -------
    dict[str, np.ndarray]
        "longitudinal" and "lateral": the coefficients [1, a3, a2, a1, a0] of s^4 + a3 * s^3 + a2 * s^2 + a1 * s + a0,
        highest power first as from `np.poly()`, so that `np.polyval(p, s)` gives its value and `np.roots(p)` the
        eigenvalues [1/sec]. For a batch, the coefficients come first, as `np.polyval()` and `np.roots()` take them: (5, ...),
        such as (5, 2, 3) for speeds of shape (3,) and masses of shape (2, 1).

    Notes
    -----
    **No real eigenvalue faster than sigma.** p(sigma) is the product of (sigma - eigenvalue) over the four
    eigenvalues. A complex pair gives |sigma - eigenvalue|^2 > 0, so p(sigma) < 0 exactly where an odd number of real
    eigenvalues are above sigma. So if at most one of them can be above sigma, p(sigma) >= 0 says that none is. For the
    lateral modes, this holds while the roll subsidence (and the Dutch roll, if it does not oscillate) stays below
    sigma, and then p(sigma) >= 0 says that the spiral is below sigma. It stays smooth where the spiral and the roll
    subsidence merge into a slow oscillation, which it does not see, as no complex pair: constrain the damping of the
    oscillations with `get_modes()`. Near the spiral's eigenvalue, p(sigma) is about (sigma - spiral) times the roll
    subsidence's magnitude times the square of the Dutch roll's natural frequency; dividing it by a fixed number of
    that size scales it. For a spiral that doubles in no less than 20 s:

    >>> aero = asb.AeroBuildup(
    >>>     airplane=airplane, op_point=op_point, xyz_ref=mass_props.xyz_cg
    >>> ).run_with_stability_derivatives(u=True)
    >>> polynomials = get_characteristic_polynomials(airplane, op_point, mass_props, aero)
    >>> spiral_is_slow = np.polyval(polynomials["lateral"], np.log(2) / 20) >= 0

    Likewise, a0 = p(0) < 0 means a real positive eigenvalue, as of an airplane that is statically unstable (in the
    longitudinal polynomial) or has a spiral that diverges (in the lateral one).

    **All four eigenvalues stable** (Routh and Hurwitz): all have negative real parts if and only if a3 > 0, a1 > 0,
    a0 > 0, and a3 * a2 * a1 - a1^2 - a3^2 * a0 > 0 (then a2 > 0, too):

    >>> _, a3, a2, a1, a0 = polynomials["longitudinal"]
    >>> is_stable = [a3 > 0, a1 > 0, a0 > 0, a3 * a2 * a1 - a1**2 - a3**2 * a0 > 0]
    """
    return {
        name: np.stack(np.broadcast_arrays(1.0, *_characteristic_polynomial(A)))
        for name, A in zip(
            ("longitudinal", "lateral"),
            _linearized_dynamics(airplane, op_point, mass_props, aero, g),
        )
    }


def _characteristic_polynomial(
    A: list[list[Vectorizable]],
) -> tuple[Vectorizable, Vectorizable, Vectorizable, Vectorizable]:
    """
    Give the coefficients (a3, a2, a1, a0) of the characteristic polynomial s^4 + a3 * s^3 + a2 * s^2 + a1 * s + a0 of a
    4x4 matrix, given as nested lists. They are the sums of its principal minors.
    """

    def minor(rows, cols):
        if len(rows) == 0:
            return 1
        return sum(
            (-1) ** i * A[rows[0]][col] * minor(rows[1:], cols[:i] + cols[i + 1 :])
            for i, col in enumerate(cols)
        )

    a3, a2, a1, a0 = [
        (-1) ** n * sum(minor(rows, rows) for rows in combinations(range(4), n))
        for n in (1, 2, 3, 4)
    ]
    return a3, a2, a1, a0


def _size(a):
    """The size of the eigenvalues of s^4 + a3 * s^3 + a2 * s^2 + a1 * s + a0, from its coefficients (a3, a2, a1, a0)."""
    a3, a2, a1, a0 = a
    return np.abs(a3) + np.abs(a2) ** 0.5 + np.abs(a1) ** (1 / 3) + np.abs(a0) ** 0.25


def _divided(a, scale):
    """
    The coefficients of the polynomial whose eigenvalues are those of `a` divided by `scale`: exactly, for a power of 2.

    The modes are computed from the polynomial so divided, whose eigenvalues are of size 1, so that what they are, and
    where they are NaN, doesn't depend on the unit of time: with the fixed floors of 1e-30 in this module, which keep
    square roots and quotients finite where they are zero, and the powers of up to 12 in the resolvent cubic, the modes
    were NaN or misnamed at eigenvalues below 0.01 rad/s, and in single precision above 100 rad/s, too.
    """
    return tuple(np.divide(c, scale ** (i + 1)) for i, c in enumerate(a))


def _sqrt(x, scale):  # A square root with bounded derivatives, accurate to sqrt(eps) * scale, eps the precision of x
    return np.sqrt(np.fmax(x, 0) + _precision(x, scale) * scale**2 + 1e-30)


def _resolvent_roots(a):
    """
    Give the real roots of the resolvent cubic of the polynomial with the coefficients `a`, by Ferrari's method.

    The factors s^2 + p1 * s + q1 and s^2 + p2 * s + q2 follow from y = q1 + q2, which is a root of the cubic
    y^3 - a2 * y^2 + (a1 * a3 - 4 * a0) * y + (4 * a0 * a2 - a0 * a3^2 - a1^2). Each real root pairs the eigenvalues in
    another way.

    Returns whether the cubic has one real root, that root (Cardano), and, for where it has three, these three (Viete):
    the largest, the smallest, and the middle one. Each of these three keeps its place while the cubic has three, and
    where it comes to have one, that one continues the largest if R > 0, and the smallest if R < 0.
    """
    a3, a2, a1, a0 = a
    c1 = a1 * a3 - 4 * a0
    c0 = 4 * a0 * a2 - a0 * a3**2 - a1**2
    P = (
        a2**2 - 3 * c1
    ) / 9  # With y = a2 / 3 + t, the cubic is t^3 - 3 * P * t - 2 * R
    R = (2 * a2**3 - 9 * a2 * c1 - 27 * c0) / 54

    # If the cubic has one real root (Cardano). Where P < 0, R can change sign, and this stays smooth there.
    root_cubed = np.abs(R) + _sqrt(R**2 - P**3, scale=R)
    root = np.exp(np.log(root_cubed) / 3)
    y_if_one = a2 / 3 + np.where(R >= 0, 1, -1) * (root + P / root)

    # If it has three (Viete). Where it has one, this gets neutral inputs, so that its derivatives stay finite.
    has_one = R**2 >= P**3
    sqrt_P = _sqrt(P, scale=a2)
    ratio = np.where(has_one, 0.0, R) / np.where(has_one, 1.0, sqrt_P**3)
    bound = 1 - _precision(ratio)  # Below 1, where arccos has a finite slope
    angle = np.arccos(np.fmin(np.fmax(ratio, -bound), bound)) / 3
    y_if_three = [
        a2 / 3 + 2 * sqrt_P * np.cos(angle + 2 * np.pi * k / 3) for k in range(3)
    ]

    return has_one, R, y_if_one, y_if_three


def _gives_real_factors(a, y):
    """
    Whether the root y of the resolvent cubic pairs the eigenvalues into two real factors: then (p1 - p2)^2 and
    (q1 - q2)^2 are not negative, up to the accuracy of y near a double root of the cubic, sqrt(eps) of its size, for
    the precision eps of the numbers (1.5e-8 in float64, 3.5e-4 in float32).
    """
    a3, a2, a1, a0 = a
    tolerance = _precision(*a, y) ** 0.5
    return np.logical_and(
        a3**2 - 4 * (a2 - y) >= -tolerance * (a3**2 + 4 * np.abs(a2) + 4 * np.abs(y)),
        y**2 - 4 * a0 >= -tolerance * (y**2 + 4 * np.abs(a0)),
    )


def _factor_characteristic_polynomial(
    a: tuple[Vectorizable, Vectorizable, Vectorizable, Vectorizable],
    choice: Vectorizable,
    direction: tuple[Vectorizable, Vectorizable, Vectorizable] | None,
    scale: Vectorizable,
) -> list[tuple[Vectorizable, Vectorizable]]:
    """
    Factor the polynomial s^4 + a3 * s^3 + a2 * s^2 + a1 * s + a0 into two real quadratics, in the way that `choice` and
    `direction` give. `_decide_factors()` gives these, and `scale`, by which it divides the eigenvalues first, so that
    the factors, and which of them are NaN, don't depend on the units of time (a number, held in an optimization).
    `direction` is of the polynomial so divided.

    Works elementwise on arrays, and in an optimization, unlike `np.linalg.eigvals()`. For fixed `choice` and
    `direction`, the factors are smooth functions of the coefficients (C-infinity), through the points where a pair of
    eigenvalues turns from complex to real, too.

    Where the pairing that `choice` gives has no real factors, the factors are NaN: where two eigenvalues of different
    factors have merged into a complex pair, which shows as a root of the resolvent cubic that gives no real factors, or
    as a cubic with one real root that does not continue the chosen one. They are NaN also where Newton's method has
    not converged to sqrt(eps) of the coefficients' scale (eps, the precision of the numbers: 1.5e-8 in float64), as for
    two complex pairs that are almost the same.

    Parameters
    ----------
    a : tuple
        The coefficients (a3, a2, a1, a0).
    choice : Vectorizable
        Which root of the resolvent cubic, if it has three real ones: 0 for the largest, 1 for the smallest, 2 for the
        middle one. If the cubic has one root, that one, as long as it can continue the chosen one. A cut is needed
        somewhere, since the roots of the cubic swap places around a triple eigenvalue. For 0 and 1, it is where the
        complex pair comes near the real axis on the side of the two real eigenvalues where the other choice continues,
        and there the factors are NaN: for 0, in the circle whose diameter joins the real eigenvalues (where R < 0), and
        for 1, outside them, where (a - x) * (a - y) > b^2 for the pair a +- b i and the real eigenvalues x and y.
    direction : tuple[Vectorizable, Vectorizable, Vectorizable] | None
        (u_p, u_q, u_d). Where u_d is not zero, the first factor is the one with the smaller discriminant
        p^2 / 4 - q if u_d > 0, and the one with the larger if u_d < 0; u_p and u_q are not used. Otherwise, the
        first factor is the one for which (p1 - p2) * u_p + (q1 - q2) * u_q > 0. None gives either order while
        deciding the names.

        The order by the discriminants holds wherever the cubic has one real root (a complex pair and two real
        eigenvalues, whose discriminant is larger), and for the smallest root wherever the factors are real and do
        not share a root. Elsewhere, any rule has a cut where the order jumps, since a loop of the coefficients can
        exchange the factors of the largest root.

    Returns
    -------
    list[tuple[Vectorizable, Vectorizable]]
        The coefficients (p, q) of the factors s^2 + p * s + q.
    """
    a = _divided(a, scale)
    a3, a2, a1, a0 = a
    has_one, R, y_if_one, y_if_three = _resolvent_roots(a)
    y = np.where(
        has_one,
        y_if_one,
        np.where(
            choice == 0,
            y_if_three[0],
            np.where(choice == 1, y_if_three[1], y_if_three[2]),
        ),
    )

    # The differences (p1 - p2, q1 - q2) are a vector v, known up to its sign: v v^T has the entries below. Then
    # v v^T u / |v . u| is v, with the sign that `direction` gives, smoothly while v . u is not zero.
    dp2 = a3**2 - 4 * (a2 - y)
    dq2 = y**2 - 4 * a0
    dpdq = a3 * y - 2 * a1
    if direction is None:
        # At the reference only. Use the larger component in common units. The products q can
        # coincide even when the sums p are well separated, and vice versa.
        by_sum = dp2 * (a3**2 + np.abs(a2) + np.abs(y)) >= dq2
        u_p, u_q = np.where(by_sum, 1, 0), np.where(by_sum, 0, 1)
    else:
        u_p, u_q, u_d = direction
        by_discriminant = u_d != 0  # With u_p = -a3 * u_q / 4, (p1 - p2) * u_p + (q1 - q2) * u_q is -u_q (D1 - D2)
        u_q = np.where(by_discriminant, u_d, u_q)
        u_p = np.where(by_discriminant, np.multiply(-a3, u_q) / 4, u_p)
    length = _sqrt(
        dp2 * u_p**2 + 2 * dpdq * u_p * u_q + dq2 * u_q**2,
        scale=(np.abs(dp2) * u_p**2 + np.abs(dq2) * u_q**2) ** 0.5,
    )
    p_difference = (dp2 * u_p + dpdq * u_q) / length
    q_difference = (dpdq * u_p + dq2 * u_q) / length
    p1, p2 = (a3 + p_difference) / 2, (a3 - p_difference) / 2
    q1, q2 = (y + q_difference) / 2, (y - q_difference) / 2

    ##### Polish with Newton's method (in this form, known as Bairstow's method)
    # This removes the rounding errors, and makes the derivatives exact too: those of the starting point vanish.
    def newton_step(p, q, p_other, q_other, r3, r2, r1, r0):
        # The change of a factor F that removes the residual r3 * s^3 + r2 * s^2 + r1 * s + r0,
        # which is (residual) / (other factor), modulo F.
        r1, r0 = r1 - p * r2 + (p**2 - q) * r3, r0 - q * r2 + p * q * r3
        dp, dq = p_other - p, q_other - q
        resultant = dq**2 - dp * dq * p + dp**2 * q  # Zero if the factors share a root
        negligible = 1e-14 * (a3**2 + np.abs(a2)) ** 2
        inverse = resultant / (resultant**2 + negligible**2 + 1e-30)
        return (
            p + inverse * (r1 * dq - r0 * dp),
            q + inverse * (r0 * (dq - dp * p) + r1 * dp * q),
        )

    for _ in range(3):
        residuals = (
            a3 - (p1 + p2),
            a2 - (q1 + q2 + p1 * p2),
            a1 - (p1 * q2 + p2 * q1),
            a0 - q1 * q2,
        )
        (p1, q1), (p2, q2) = (
            newton_step(p1, q1, p2, q2, *residuals),
            newton_step(p2, q2, p1, q1, *residuals),
        )

    ##### Where the chosen pairing has no real factors, or Newton's method has not converged: NaN
    size = _size(a)
    residuals = (
        a3 - (p1 + p2),
        a2 - (q1 + q2 + p1 * p2),
        a1 - (p1 * q2 + p2 * q1),
        a0 - q1 * q2,
    )
    has_converged = functools.reduce(
        np.logical_and,
        [
            np.abs(r) <= _precision(*a) ** 0.5 * size ** (i + 1)
            for i, r in enumerate(residuals)
        ],
    )
    # Where the cubic has one root, the factors are a complex pair, a +- b i, and two real eigenvalues, x and y. Where the
    # pair becomes real outside [x, y], they continue the largest of three roots, and where inside, the smallest. So
    # the largest is valid but near the axis inside, where s = (a - x) * (a - y) < 0 and b^2 < -s (where R < 0), and
    # the smallest but near the axis outside, where s > 0 and b^2 < s.
    first_is_complex = p1**2 / 4 - q1 <= p2**2 / 4 - q2
    p_c, q_c = np.where(first_is_complex, p1, p2), np.where(first_is_complex, q1, q2)
    p_r, q_r = np.where(first_is_complex, p2, p1), np.where(first_is_complex, q2, q1)
    s = p_c**2 / 4 - p_c * p_r / 2 + q_r
    continues = np.where(
        choice == 0,
        R > 0,
        np.logical_and(choice == 1, np.logical_or(s <= 0, q_c - p_c**2 / 4 >= s)),
    )
    is_valid = functools.reduce(
        np.logical_and,
        [
            np.logical_or(np.logical_not(has_one), continues),
            _gives_real_factors(a, y),
            has_converged,
        ],
    )
    return [
        (np.where(is_valid, np.multiply(p, scale), np.nan), np.where(is_valid, np.multiply(q, scale**2), np.nan))
        for p, q in ((p1, q1), (p2, q2))
    ]


def _roots(p, q):
    """
    Give the two roots of s^2 + p * s + q as (real part, imaginary part), fastest first.
    """
    discriminant = p**2 / 4 - q
    is_oscillatory = discriminant < 0
    root = (np.abs(discriminant) + 1e-30) ** 0.5
    fast = -p / 2 + np.where(p > 0, -root, root)  # If real
    slow = q / fast  # If real
    imag = np.where(is_oscillatory, root, 0)
    return (
        (np.where(is_oscillatory, -p / 2, fast), imag),
        (np.where(is_oscillatory, -p / 2, slow), imag),
    )


def _magnitude(eigenvalue):
    return (eigenvalue[0] ** 2 + eigenvalue[1] ** 2 + 1e-30) ** 0.5


def _decide_factors(a, roll_damping=None):
    """
    Decide how to factor the characteristic polynomial, so that the first factor is the short period (if
    `roll_damping` is None) or the Dutch roll, by the rules in the notes of `get_modes()`.

    Takes numbers (or the arrays that JAX traces), and works elementwise.

    Returns
    -------
    tuple
        The `choice`, the `direction` and the `scale` for `_factor_characteristic_polynomial()`, and, for the lateral
        modes, the sign of the square root in the roll subsidence, -p / 2 + sign * sqrt(p^2 / 4 - q), of the other
        factor. It decides for the polynomial whose eigenvalues are divided by `scale`, the power of 2 nearest to their
        size (`_divided()`).
    """
    scale = np.exp2(np.rint(np.log2(_size(a))))
    a = _divided(a, scale)
    if roll_damping is not None:
        roll_damping = roll_damping / scale
    has_one, R, _, y_if_three = _resolvent_roots(a)
    # Where the cubic has three real roots, the largest one in magnitude of those that give real factors: it pairs
    # complex conjugates, or else the two largest eigenvalues (by time scale). Where it has one, the root that would
    # continue it.
    sizes = [np.where(_gives_real_factors(a, y), np.abs(y), -1) for y in y_if_three]
    largest = np.where(
        np.logical_and(sizes[0] >= sizes[1], sizes[0] >= sizes[2]),
        0,
        np.where(sizes[1] >= sizes[2], 1, 2),
    )
    choice = np.where(has_one, np.where(R > 0, 0, 1), largest)
    (p1, q1), (p2, q2) = _factor_characteristic_polynomial(a, choice, None, 1.0)
    # For the lateral modes: where the complex pair lies between the two real eigenvalues, the smallest root, which
    # continues it wherever the pair stays between them, also where it turns real (the largest is NaN inside the
    # circle on them). Such a Dutch roll is held by the discriminants, which order the factors where the cubic has one
    # root (below). Not for the longitudinal modes: there, a short period that oscillates as the phugoid does would
    # be ordered by the discriminants where their imaginary parts are equal, which a fixed direction leaves alone.
    is_lateral = roll_damping is not None
    if is_lateral:
        complex_first = p1**2 / 4 - q1 <= p2**2 / 4 - q2
        p_c, p_r = np.where(complex_first, p1, p2), np.where(complex_first, p2, p1)
        q_r = np.where(complex_first, q2, q1)
        choice = np.where(np.logical_and(has_one, p_c**2 / 4 - p_c * p_r / 2 + q_r < 0), 1, choice)
    roots = [_roots(p1, q1), _roots(p2, q2)]
    first_is_faster = _magnitude(roots[0][0]) >= _magnitude(roots[1][0])
    roll_sign = None

    if roll_damping is None:
        first_is_mode = first_is_faster
    else:
        oscillates = [r[0][1] > 0 for r in roots]
        fast_oscillates = np.where(first_is_faster, oscillates[0], oscillates[1])
        slow_oscillates = np.where(first_is_faster, oscillates[1], oscillates[0])

        # If all four are real: the spiral is the slowest, the roll subsidence the one closest to the roll damping of
        # the others, and the Dutch roll the other two. These pair (Dutch roll)(roll subsidence, spiral).
        reals = [roots[i][j][0] for i in (0, 1) for j in (0, 1)]

        def is_least(x):
            return [
                functools.reduce(
                    np.logical_and,
                    [
                        x[i] < x[j] if j < i else x[i] <= x[j]
                        for j in range(4)
                        if j != i
                    ],
                )
                for i in range(4)
            ]

        is_spiral = is_least([np.abs(r) for r in reals])
        is_roll = is_least(
            [
                np.where(s, np.inf, np.abs(r - roll_damping))
                for r, s in zip(reals, is_spiral)
            ]
        )

        def sum_of(is_it):
            return sum(np.where(i, r, 0) for r, i in zip(reals, is_it))

        roll, spiral = sum_of(is_roll), sum_of(is_spiral)
        # The remaining two roots are known. Their product need not vanish at a neutral spiral.
        other_two = [np.logical_not(np.logical_or(s, r)) for s, r in zip(is_spiral, is_roll)]
        p_dutch_roll = -sum_of(other_two)
        q_dutch_roll = functools.reduce(
            lambda x, y: x * y, [np.where(i, r, 1) for r, i in zip(reals, other_two)]
        )
        p_roll_and_spiral, q_roll_and_spiral = -(roll + spiral), roll * spiral
        y = q_roll_and_spiral + q_dutch_roll
        distances = [np.abs(y_k - y) for y_k in y_if_three]
        closest = np.where(
            np.logical_and(distances[0] <= distances[1], distances[0] <= distances[2]),
            0,
            np.where(distances[1] <= distances[2], 1, 2),
        )
        is_real = np.logical_and(
            np.logical_not(has_one), np.logical_not(np.logical_or(fast_oscillates, slow_oscillates))
        )
        choice = np.where(is_real, closest, choice)
        p1, q1 = np.where(is_real, p_dutch_roll, p1), np.where(is_real, q_dutch_roll, q1)
        p2, q2 = np.where(is_real, p_roll_and_spiral, p2), np.where(is_real, q_roll_and_spiral, q2)
        # With one real root of the cubic the oscillation has the smaller discriminant,
        # even where its imaginary part rounds to zero.
        first_is_mode = np.where(
            has_one,
            p1**2 / 4 - q1 <= p2**2 / 4 - q2,
            np.logical_or(is_real, np.where(fast_oscillates, first_is_faster, np.logical_not(first_is_faster))),
        )
        # The roll subsidence is the faster root of the other factor, or the one found above
        other = [
            np.where(first_is_mode, roots[1][j][0], roots[0][j][0]) for j in (0, 1)
        ]
        p_other = np.where(first_is_mode, p2, p1)
        roll = np.where(is_real, roll, other[0])
        roll_sign = np.where(roll >= -p_other / 2, 1.0, -1.0)

    sign = np.where(first_is_mode, 1.0, -1.0)
    # For the smallest root, four real eigenvalues pair the outer two against the inner two.
    # The outer pair has the larger discriminant. With one complex pair its discriminant is
    # the smaller one. Hold which is which, not the normal to a fixed line in (p, q): for the smallest root, and
    # where the cubic has one root, so that the names hold while the complex pair stays one, and across where it
    # turns real. The difference of discriminants is a3 (p1 - p2) / 4 - (q1 - q2). Where the factors are NaN here,
    # so is the direction, as for the other choices: no names were decided.
    inner_first = np.sign(p2**2 / 4 - q2 - (p1**2 / 4 - q1))  # 1 where the first factor is the inner one
    by_discriminant = np.logical_or(choice == 1, np.logical_and(has_one, is_lateral))
    direction = (
        np.where(by_discriminant, 0.0, sign * (p1 - p2) / (p1**2 + p2**2 + 1e-30)),
        np.where(by_discriminant, 0.0, sign * (q1 - q2) / (q1**2 + q2**2 + 1e-30)),
        np.where(by_discriminant, sign * inner_first, 0.0),
    )
    return choice, direction, scale, roll_sign


def _is_same_pairing(held, new, *values) -> bool:
    """Whether two choices of `_decide_factors()` give the same factors at these values (see `hold()`)."""
    factors = [_factor_characteristic_polynomial(values[:4], *choice[:3]) for choice in (held, new)]
    return bool(onp.allclose(*factors, equal_nan=True) and onp.array_equal(held[3], new[3]))


def get_modes(
    airplane: Airplane,
    op_point: OperatingPoint,
    mass_props: MassProperties,
    aero: dict[str, Vectorizable],
    g: float = 9.81,
) -> dict[str, dict[str, Vectorizable]]:
    """
    Compute the standard rigid-body dynamic modes of an aircraft in steady, level flight.

    These come from the eigenvalues of the linearized equations of motion; see
    `get_linearized_dynamics()` for the equations and their assumptions. In a climb or a
    descent, they can give the wrong sign of the spiral; for an airplane in trim, use
    `trim.linearize().modes()`, which holds in climbs and turns and counts the added mass of the
    air. Give it "CLu", "CDu" and "Cmu", from `run_with_stability_derivatives(u=True)`: without
    them, the coefficients don't change with the speed at a fixed angle of attack (it warns), but at
    low Reynolds numbers an airfoil's moment does, and that can turn the phugoid's sign. For a glider
    of 0.7 kg and 2 m of span at 14 m/s (a Reynolds number of 240,000), Cmu = -0.019 makes a
    phugoid that dies out (-0.105 1/s) a divergence of the speed: +0.185 1/s by
    `trim.linearize().modes()`, which differentiates the analysis in speed too, and +0.18 1/s in a
    flight in time from a small upset. Works with arrays of
    operating points, and in an optimization, so that the modes can be constrained within an
    optimization problem.

    Parameters
    ----------
    airplane : Airplane
        The airplane to analyze. Its reference quantities (`s_ref`, `c_ref`, `b_ref`) are used.
    op_point : OperatingPoint
        The trim operating point. Its velocity, atmosphere, and angle of attack are used.
    mass_props : MassProperties
        The aircraft's mass properties, in geometry axes. Its `mass`, `Ixx`, `Iyy`, `Izz`, and
        `Ixz` are used.
    aero : dict[str, Vectorizable]
        A dictionary of the aircraft's nondimensional aerodynamic coefficients and stability
        derivatives at trim, about the center of gravity. A dictionary in this format is
        returned by, e.g., `asb.AeroBuildup(...).run_with_stability_derivatives(u=True)`.

        Required keys: "CL", "CD", "Cma", "Cmq", "CYb", "CYr", "Clb", "Clp", "Clr", "Cnb", and
        "Cnr". The others, such as "CLa" and "CLu", are optional, but the modes are more accurate with
        them. See `get_linearized_dynamics()` for the full list, and for what is assumed if
        they are not given.
        From secants by the angles (`run_with_stability_derivatives(alpha_step_deg=2)`), the modes are those of
        motions of about that size, not of the small motions that decide whether a mode grows.
    g : float
        Gravitational acceleration. [m/s^2]

    Returns
    -------
    dict[str, dict[str, Vectorizable]]
        A nested dictionary. The top-level keys are the mode names:
        "phugoid", "short_period", "roll_subsidence", "dutch_roll", and "spiral".

        The phugoid, the short period, and the Dutch roll are each a pair of eigenvalues, the
        roots of a quadratic factor s^2 + p * s + q of the characteristic polynomial. Their
        dictionaries have:

        * "natural_frequency": sqrt(q) [rad/sec].
        * "damping_ratio": p / (2 * sqrt(q)) [nondimensional]. Above 1 if the mode does not
          oscillate.

        Both are NaN if q < 0, where one of the two eigenvalues is real and positive (e.g., the
        short period of an airplane that is statically unstable), and in an optimization where the
        named pairs no longer exist (see the notes). For constraints in an
        optimization, use these two: they are smooth (C-infinity) for q > 0, also where the mode
        starts to oscillate.

        The roll subsidence and the spiral are each one real eigenvalue. Their dictionaries
        have:

        * "eigenvalue_real": the eigenvalue [1/sec]. Negative indicates a stable mode. For
          constraints in an optimization, use this one: it is smooth while it stays real and
          does not meet the other one. If they merge into a slow oscillation (the "lateral
          phugoid"), both entries give its eigenvalue.
        * "damping_ratio": 1 if the mode is stable, -1 if not, as for any real eigenvalue.

        All dictionaries also have, for analysis, not for constraints:

        * "eigenvalue_real": Real part of the mode's eigenvalue [1/sec]. Negative indicates a
          stable (damped) mode.
        * "eigenvalue_imag": Imaginary part of the mode's eigenvalue [rad/sec]. Nonzero indicates
          an oscillatory mode.

        If a mode of two eigenvalues does not oscillate, these give the least stable one. Where a
        mode starts or stops to oscillate, they have a kink of infinite slope, which no
        formulation can avoid.

        The "phugoid" entry also includes "eigenvalue_imag_approx" and "damping_ratio_approx",
        from simpler closed-form approximations (Drela, "Flight Vehicle Aerodynamics", MIT
        Press, 2014, Eqs. 9.55-9.57).

    Notes
    -----
    The names follow these rules, which matter for unusual aircraft:

    * The short period is the pair of longitudinal eigenvalues that contains the fastest one
      (i.e., the one with the largest magnitude); the phugoid is the other pair.
    * The Dutch roll is the oscillatory pair of lateral eigenvalues. The roll subsidence and the
      spiral are the other two, of which the roll subsidence is the faster one.
    * If roll subsidence and spiral merge into a second, slower oscillation, the Dutch roll is
      the pair that contains the fastest eigenvalue.
    * If all four lateral eigenvalues are real (e.g., with too small a vertical tail), the spiral
      is the slowest one, the roll subsidence is the one closest to the roll damping derivative
      (the second diagonal entry of "A_lateral"), and the Dutch roll is the other two.

    In an optimization, the rules apply at the initial guess, and the names stay with these
    eigenvalues while the optimizer moves them, so that no mode jumps from one pair of
    eigenvalues to another: a mode that starts to oscillate, or stops, keeps its name. For
    arrays that JAX traces, which have no values, the rules apply to the traced values.

    The names at the solution depend only on the initial guess, not on the path of the optimizer.
    For the usual airplane, whose Dutch roll oscillates between the roll subsidence and the spiral
    at the initial guess, they stay with the same eigenvalues wherever the Dutch roll moves while
    it oscillates, and where it stops oscillating between the two others. All lateral modes are
    NaN where these names can't be carried on: where two eigenvalues of different modes merge
    (below), and where the Dutch roll comes near the real axis beyond the roll subsidence or beyond
    the spiral: where its imaginary part is less than the square root of the product of the
    distances of its real part from these two. From
    other initial guesses (two oscillating pairs, as the usual short period and phugoid; four real
    lateral eigenvalues; a Dutch roll beyond the roll subsidence or the spiral), the modes are NaN
    in a similar region, and once the optimizer has moved them past it, the names can be other
    ones than those that the eigenvalues carried along. No way of naming them can avoid that. The
    names are then those that the rules give at the solution, or the solve warns that they are
    other ones, for the modes (longitudinal or lateral) that the objective or a constraint uses:
    then build the problem again in a new `Opti`, with `opti.set_initial(sol, initialize_duals=True)`
    as its first line, and solve it again. Modes that the problem does not use change nothing that
    it solves: for them, `sol(modes)` warns instead, where the names are other ones; compute them
    again from the solution's numbers, `get_modes(sol(airplane), ...)`.

    If the optimizer moves two eigenvalues of different modes until they merge into a complex
    pair, these modes no longer exist as named, and all outputs of the two pairs (of the
    longitudinal or the lateral modes) are NaN, so that the solve stops or steps back. This is
    common from a statically unstable initial guess (`Cma > 0`): there, the fast pitch root pairs
    with the divergence, and the slow pair oscillates; on the way to stability, the slow pair
    splits between the short period and the phugoid. So start from an initial guess whose modes
    are of the same kind as at the solution, such as a statically stable one, or build the
    problem again from a solution (the names are decided when `get_modes()` runs). The solve warns
    if the rules give other names at the solution to modes that the problem uses (and `sol()` of
    the others).

    Where two eigenvalues merge, they are not differentiable (their derivatives are infinite), however
    they are computed. For a constraint that must hold there too, such as on a spiral that an
    optimizer may move into another mode, use `get_characteristic_polynomials()`: its coefficients
    are smooth everywhere, and its docstring shows how to write such constraints with them.
    """
    A_longitudinal, A_lateral = _linearized_dynamics(
        airplane, op_point, mass_props, aero, g
    )
    modes = _modes(
        _characteristic_polynomial(A_longitudinal),
        _characteristic_polynomial(A_lateral),
        roll_damping=A_lateral[1][1],
    )
    modes["phugoid"]["eigenvalue_imag_approx"] = 2**0.5 * g / op_point.velocity
    modes["phugoid"]["damping_ratio_approx"] = 2**-0.5 * aero["CD"] / aero["CL"]

    return modes


def _modes(a_longitudinal: tuple, a_lateral: tuple, roll_damping: Vectorizable) -> dict[str, dict[str, Vectorizable]]:
    """
    The modes of `get_modes()`, but the approximations of the phugoid, from the coefficients (a3, a2, a1, a0) of the
    characteristic polynomials of the longitudinal and the lateral modes, and the roll damping (the derivative of the roll
    acceleration by the roll rate, which tells the roll subsidence where all four lateral eigenvalues are real).
    """

    def factor(a, roll_damping=None):
        """Give the factors (mode, other), and the sign of the roll subsidence in the other."""
        inputs = [*a] if roll_damping is None else [*a, roll_damping]
        modes = "the short period and the phugoid" if roll_damping is None else "the Dutch roll, roll subsidence and spiral"
        choice, direction, scale, roll_sign = hold(
            lambda *values: _decide_factors(values[:4], *values[4:]),
            *inputs,
            message=f"which eigenvalues are {modes} (see `get_modes()`)",
            same=_is_same_pairing,
            built_on_args=True,  # The factors of `a`: a choice that the problem does not use changes nothing it solves
        )
        return _factor_characteristic_polynomial(a, choice, direction, scale), roll_sign, scale

    def to_float(x):  # For scalar inputs, np.where() gives 0-dimensional arrays
        return onp.asarray(x)[()] if np.library_of(x) is None else x

    def pair(p, q, scale):  # With the eigenvalues divided by `scale` for `_roots()`, as for the factors
        fast, slow = _roots(np.divide(p, scale), np.divide(q, scale**2))
        less_stable = [np.multiply(np.where(fast[0] >= slow[0], f, s), scale) for f, s in zip(fast, slow)]
        with onp.errstate(invalid="ignore"):  # NaN if q < 0, as the docstring says, without NumPy's warning
            natural_frequency = q**0.5
        return {
            "eigenvalue_real": to_float(less_stable[0]),
            "eigenvalue_imag": to_float(less_stable[1]),
            "natural_frequency": to_float(natural_frequency),
            "damping_ratio": to_float(p / (2 * natural_frequency)),
        }

    modes = {}

    ##### Longitudinal modes
    (short_period, phugoid), _, scale = factor(a_longitudinal)
    modes["phugoid"] = pair(*phugoid, scale)
    modes["short_period"] = pair(*short_period, scale)

    ##### Lateral modes
    (dutch_roll, (p, q)), sign, scale = factor(a_lateral, roll_damping=roll_damping)
    modes["dutch_roll"] = pair(*dutch_roll, scale)

    # The roll subsidence is -p / 2 + sign * sqrt(p^2 / 4 - q), and the spiral the other root. Each formula is the
    # one without cancellation, of two that are the same. Of the eigenvalues divided by `scale`, as in `pair()`.
    p, q = np.divide(p, scale), np.divide(q, scale**2)
    discriminant = p**2 / 4 - q
    is_oscillatory = discriminant < 0
    root = (np.abs(discriminant) + 1e-30) ** 0.5

    def real_root(sign):
        return np.where(sign * p <= 0, -p / 2 + sign * root, q / (-p / 2 - sign * root))

    imag = np.where(is_oscillatory, root, 0)
    for name, s in (("roll_subsidence", sign), ("spiral", -sign)):
        eigenvalue = (np.where(is_oscillatory, -p / 2, real_root(s)), imag)
        modes[name] = {
            "eigenvalue_real": to_float(np.multiply(eigenvalue[0], scale)),
            "eigenvalue_imag": to_float(np.multiply(eigenvalue[1], scale)),
            "damping_ratio": -eigenvalue[0] / _magnitude(eigenvalue),
        }

    return modes
