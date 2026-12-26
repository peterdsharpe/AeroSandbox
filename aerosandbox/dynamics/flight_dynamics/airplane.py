from itertools import combinations

from aerosandbox.geometry.airplane import Airplane
from aerosandbox.library.aerodynamics.inviscid import CL_over_Cl
from aerosandbox.performance import OperatingPoint
from aerosandbox.weights import MassProperties
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Vectorizable


def _linearized_dynamics(
    airplane: Airplane,
    op_point: OperatingPoint,
    mass_props: MassProperties,
    aero: dict[str, float],
    g: float,
) -> tuple[list[list[Vectorizable]], list[list[Vectorizable]]]:
    """
    Compute the entries of the matrices that `get_linearized_dynamics()` returns.

    The entries are kept as nested lists, so that each one may be an array (vectorized operating
    points) or a CasADi expression.
    """
    mass_props._check_that_it_has_inertia()

    S = airplane.s_ref
    c = airplane.c_ref
    b = airplane.b_ref
    V = op_point.velocity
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
    M_u = moment * aero.get("Cmu", 0)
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

    return A_longitudinal, A_lateral


def get_linearized_dynamics(
    airplane: Airplane,
    op_point: OperatingPoint,
    mass_props: MassProperties,
    aero: dict[str, float],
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
    z-axis down). Thrust stays constant and passes through the center of gravity. Altitude
    (i.e., density) and heading are not states, since they hardly affect the other modes.

    The mass of the air that moves with the airplane is left out. It matters only for very light
    aircraft: AVL includes it, and gives a 14% slower roll subsidence for a glider of 0.84 kg.

    Parameters
    ----------
    airplane : Airplane
        The airplane to analyze. Its reference quantities (`s_ref`, `c_ref`, `b_ref`) are used.
    op_point : OperatingPoint
        The trim operating point. Its velocity, atmosphere, and angle of attack are used.
    mass_props : MassProperties
        The aircraft's mass properties, in geometry axes. Its `mass`, `Ixx`, `Iyy`, `Izz`, and
        `Ixz` are used. (Note the sign convention for `Ixz` in the `MassProperties` docstring.)
    aero : dict[str, float]
        A dictionary of the aircraft's nondimensional aerodynamic coefficients and stability
        derivatives at trim, about the center of gravity.

        A dictionary in this format is returned by, e.g.,
        `asb.AeroBuildup(...).run_with_stability_derivatives()`. (Make sure that the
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

        Optional keys, which they do not return (zero if not given):

        * "CLadot", "Cmadot": derivatives with respect to d(alpha)/dt * c / (2 * V), from the
          time that the wing's downwash takes to reach the tail.
        * "CLu", "CDu", "Cmu": derivatives with respect to u / V, which is the Mach number
          times the derivative with respect to the Mach number. If the thrust line does not
          pass through the center of gravity, add 2 * Cm to "Cmu".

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

        If the inputs are arrays of length N (e.g., many velocities), each matrix has the shape
        (N, 4, 4). CasADi inputs must be scalars.

    Examples
    --------
    >>> aero = asb.AeroBuildup(
    >>>     airplane=airplane, op_point=op_point, xyz_ref=mass_props.xyz_cg
    >>> ).run_with_stability_derivatives()
    >>> dynamics = get_linearized_dynamics(airplane, op_point, mass_props, aero)
    >>> np.linalg.eigvals(dynamics["A_longitudinal"])  # The phugoid and the short period
    """

    def to_matrix(rows):
        entries = [entry for row in rows for entry in row]
        if np.is_casadi_type(entries, recursive=True):
            if any(np.length(entry) > 1 for entry in entries):
                raise ValueError(
                    "CasADi inputs must be scalars here. `get_modes()` also takes vectors."
                )
            return np.array(rows)
        matrix = np.stack(np.broadcast_arrays(*entries), axis=-1)
        return np.reshape(matrix, (4, 4) if matrix.size == 16 else (-1, 4, 4))

    A_longitudinal, A_lateral = _linearized_dynamics(
        airplane, op_point, mass_props, aero, g
    )
    return {
        "A_longitudinal": to_matrix(A_longitudinal),
        "A_lateral": to_matrix(A_lateral),
    }


def _factor_characteristic_polynomial(
    A: list[list[Vectorizable]],
) -> list[tuple[Vectorizable, Vectorizable]]:
    """
    Factor the characteristic polynomial of a real 4x4 matrix into two real quadratics.

    Works elementwise on arrays and on CasADi expressions, unlike `np.linalg.eigvals()`.

    Parameters
    ----------
    A : list[list[Vectorizable]]
        The entries of the matrix, as nested lists.

    Returns
    -------
    list[tuple[Vectorizable, Vectorizable]]
        The coefficients (p, q) of the factors s^2 + p * s + q, in no particular order. Two
        complex conjugate eigenvalues share a factor. If all four eigenvalues are real, the two
        with the largest magnitudes share a factor.
    """

    def minor(rows, cols):
        if len(rows) == 0:
            return 1
        return sum(
            (-1) ** i * A[rows[0]][col] * minor(rows[1:], cols[:i] + cols[i + 1 :])
            for i, col in enumerate(cols)
        )

    # The polynomial is s^4 + a3 * s^3 + a2 * s^2 + a1 * s + a0. Its coefficients are the sums
    # of the principal minors.
    a3, a2, a1, a0 = [
        (-1) ** n * sum(minor(rows, rows) for rows in combinations(range(4), n))
        for n in (1, 2, 3, 4)
    ]

    def sign(x):
        return np.where(x >= 0, 1, -1)

    def sqrt(
        x, scale
    ):  # A square root with bounded derivatives, accurate to 1e-8 * scale
        return np.sqrt(np.fmax(x, 0) + 1e-16 * scale**2 + 1e-200)

    ##### Ferrari's closed-form solution
    # The factors s^2 + p1 * s + q1 and s^2 + p2 * s + q2 follow from y = q1 + q2, which is a root
    # of the cubic y^3 - a2 * y^2 + (a1 * a3 - 4 * a0) * y + (4 * a0 * a2 - a0 * a3^2 - a1^2). Since
    # q1 * q2 = a0 is fixed, its real root of the largest magnitude pairs the eigenvalues as
    # promised above.
    c1 = a1 * a3 - 4 * a0
    c0 = 4 * a0 * a2 - a0 * a3**2 - a1**2
    P = (
        a2**2 - 3 * c1
    ) / 9  # With y = a2 / 3 + t, the cubic is t^3 - 3 * P * t - 2 * R
    R = (2 * a2**3 - 9 * a2 * c1 - 27 * c0) / 54

    # If the cubic has one real root (Cardano):
    root_cubed = np.abs(R) + sqrt(R**2 - P**3, scale=R)
    root = np.exp(np.log(root_cubed) / 3)
    y_if_one = a2 / 3 + sign(R) * (root + P / root)

    # If the cubic has three real roots (Viete), take the largest or the smallest:
    sqrt_P = sqrt(P, scale=a2)
    angle = np.arccos(np.fmin(np.fmax(R / sqrt_P**3, -1 + 1e-12), 1 - 1e-12)) / 3
    y_max = a2 / 3 + 2 * sqrt_P * np.cos(angle)
    y_min = a2 / 3 + 2 * sqrt_P * np.cos(angle + 2 * np.pi / 3)
    y_if_three = np.where(np.abs(y_max) >= np.abs(y_min), y_max, y_min)

    y = np.where(R**2 >= P**3, y_if_one, y_if_three)

    q1 = (y + sign(y) * sqrt(y**2 - 4 * a0, scale=y)) / 2
    q2 = a0 / q1
    p_difference = sign((a3 * y - 2 * a1) * (q1 - q2)) * sqrt(
        a3**2 - 4 * (a2 - y), scale=a3
    )
    p1 = (a3 + p_difference) / 2
    p2 = (a3 - p_difference) / 2

    ##### Polish with Newton's method (in this form, known as Bairstow's method)
    # This removes the rounding errors, and makes the derivatives exact too.
    def newton_step(p, q, p_other, q_other, r3, r2, r1, r0):
        # The change of a factor F that removes the residual r3 * s^3 + r2 * s^2 + r1 * s + r0,
        # which is (residual) / (other factor), modulo F.
        r1, r0 = r1 - p * r2 + (p**2 - q) * r3, r0 - q * r2 + p * q * r3
        dp, dq = p_other - p, q_other - q
        resultant = dq**2 - dp * dq * p + dp**2 * q  # Zero if the factors share a root
        negligible = 1e-14 * (a3**2 + np.abs(a2)) ** 2
        inverse = resultant / (resultant**2 + negligible**2 + 1e-200)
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

    return [(p1, q1), (p2, q2)]


def get_modes(
    airplane: Airplane,
    op_point: OperatingPoint,
    mass_props: MassProperties,
    aero: dict[str, float],
    g: float = 9.81,
) -> dict[str, dict[str, float | np.ndarray]]:
    """
    Compute the standard rigid-body dynamic modes of an aircraft in steady, level flight.

    These are the eigenvalues of the linearized equations of motion; see
    `get_linearized_dynamics()` for the equations and their assumptions. Works with arrays of
    operating points, and with CasADi variables, so that the modes can be constrained within an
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
    aero : dict[str, float]
        A dictionary of the aircraft's nondimensional aerodynamic coefficients and stability
        derivatives at trim, about the center of gravity. A dictionary in this format is
        returned by, e.g., `asb.AeroBuildup(...).run_with_stability_derivatives()`.

        Required keys: "CL", "CD", "Cma", "Cmq", "CYb", "CYr", "Clb", "Clp", "Clr", "Cnb", and
        "Cnr". The others, such as "CLa", are optional, but the modes are more accurate with
        them. See `get_linearized_dynamics()` for the full list, and for what is assumed if
        they are not given.
    g : float
        Gravitational acceleration. [m/s^2]

    Returns
    -------
    dict[str, dict[str, float | np.ndarray]]
        A nested dictionary. The top-level keys are the mode names:
        "phugoid", "short_period", "roll_subsidence", "dutch_roll", and "spiral".

        Each value is itself a dictionary with keys:

        * "eigenvalue_real": Real part of the mode's eigenvalue [1/sec]. Negative indicates a
          stable (damped) mode.
        * "eigenvalue_imag": Imaginary part of the mode's eigenvalue [rad/sec]. Nonzero indicates
          an oscillatory mode.
        * "damping_ratio": The mode's damping ratio [nondimensional].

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
    * If roll subsidence and spiral merge into a second, slower oscillation, both entries give
      its eigenvalue.
    * If all four lateral eigenvalues are real (e.g., with too small a vertical tail), the spiral
      is the slowest one, the roll subsidence is the one closest to the roll damping derivative
      (the second diagonal entry of "A_lateral"), and the Dutch roll is the other two.
    * If the phugoid, the short period, or the Dutch roll does not oscillate, it consists of two
      real eigenvalues; the least stable one is given.

    At the point where a mode starts or stops to oscillate, its eigenvalue has an infinite
    derivative. Within an optimization problem, avoid constraints that hold a mode there (i.e.,
    at a damping ratio of 1).
    """
    A_longitudinal, A_lateral = _linearized_dynamics(
        airplane, op_point, mass_props, aero, g
    )

    def real_and_imaginary_parts(p, q):
        """
        Give the two roots of s^2 + p * s + q as (real part, imaginary part), fastest first.
        """
        discriminant = p**2 / 4 - q
        is_oscillatory = discriminant < 0
        root = (np.abs(discriminant) + 1e-100) ** 0.5
        fast = -p / 2 + np.where(p > 0, -root, root)  # If real
        slow = q / fast  # If real
        imag = np.where(is_oscillatory, root, 0)
        return (
            (np.where(is_oscillatory, -p / 2, fast), imag),
            (np.where(is_oscillatory, -p / 2, slow), imag),
        )

    def choose(condition, eigenvalue_if_true, eigenvalue_if_false):
        return tuple(
            np.where(condition, x, y)
            for x, y in zip(eigenvalue_if_true, eigenvalue_if_false)
        )

    def magnitude(eigenvalue):
        return (eigenvalue[0] ** 2 + eigenvalue[1] ** 2 + 1e-200) ** 0.5

    def less_stable(x, y):
        return choose(x[0] >= y[0], x, y)

    def fast_and_slow_pair(A):
        """
        Give the four eigenvalues as two pairs, of which the first one contains the fastest.
        """
        x, y = [
            real_and_imaginary_parts(p, q)
            for p, q in _factor_characteristic_polynomial(A)
        ]
        x_is_faster = magnitude(x[0]) >= magnitude(y[0])
        return (
            [choose(x_is_faster, x_i, y_i) for x_i, y_i in zip(x, y)],
            [choose(x_is_faster, y_i, x_i) for x_i, y_i in zip(x, y)],
        )

    modes = {}

    ##### Longitudinal modes
    short_period, phugoid = fast_and_slow_pair(A_longitudinal)
    modes["phugoid"] = less_stable(*phugoid)
    modes["short_period"] = less_stable(*short_period)

    ##### Lateral modes
    (fast_1, fast_2), (slow_1, slow_2) = fast_and_slow_pair(A_lateral)
    fast_oscillates = fast_1[1] > 0
    slow_oscillates = slow_1[1] > 0

    # If all four are real, `slow_2` is the slowest, and the roll subsidence is one of the others:
    def closer_to_roll_damping(x, y):
        L_p = A_lateral[1][1]
        return choose(np.abs(x[0] - L_p) <= np.abs(y[0] - L_p), x, y)

    roll_if_real = closer_to_roll_damping(
        closer_to_roll_damping(fast_1, fast_2), slow_1
    )
    dutch_roll_if_real = choose(
        roll_if_real[0] == fast_1[0],
        less_stable(fast_2, slow_1),
        choose(
            roll_if_real[0] == fast_2[0],
            less_stable(fast_1, slow_1),
            less_stable(fast_1, fast_2),
        ),
    )

    modes["roll_subsidence"] = choose(
        fast_oscillates, slow_1, choose(slow_oscillates, fast_1, roll_if_real)
    )
    modes["dutch_roll"] = choose(
        fast_oscillates, fast_1, choose(slow_oscillates, slow_1, dutch_roll_if_real)
    )
    modes["spiral"] = choose(
        np.logical_and(slow_oscillates, np.logical_not(fast_oscillates)),
        fast_2,
        slow_2,
    )

    def to_float(x):  # For scalar inputs, np.where() gives 0-dimensional arrays
        return x if np.is_casadi_type(x) else x[()]

    modes = {
        name: {
            "eigenvalue_real": to_float(eigenvalue[0]),
            "eigenvalue_imag": to_float(eigenvalue[1]),
            "damping_ratio": -eigenvalue[0] / magnitude(eigenvalue),
        }
        for name, eigenvalue in modes.items()
    }
    modes["phugoid"]["eigenvalue_imag_approx"] = 2**0.5 * g / op_point.velocity
    modes["phugoid"]["damping_ratio_approx"] = 2**-0.5 * aero["CD"] / aero["CL"]

    return modes
