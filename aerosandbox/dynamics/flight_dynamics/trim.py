import warnings
from typing import Any, Callable, Sequence

import casadi as cas

import numpy as _onp

import aerosandbox.numpy as np
from aerosandbox.numpy import _dual
from aerosandbox.aerodynamics import (
    AVL,
    AeroBuildup,
    LiftingLine,
    NonlinearLiftingLine,
    VortexLatticeMethod,
)
from aerosandbox.aerodynamics.aero_3D.stability_derivatives import (
    _get_own_airfoil_method,
)
from aerosandbox.common import ImplicitAnalysis, _VectorList
from aerosandbox.geometry import Airplane
from aerosandbox.numpy.typing import Vectorizable
from aerosandbox.performance import OperatingPoint
from aerosandbox.weights import MassProperties


class Trim(ImplicitAnalysis):
    """
    Finds the angle of attack, control deflections, and thrust at which an airplane flies steadily.

    By default, this is level, straight flight. With a bank angle, it is a steady (coordinated)
    turn, and with a flight path angle, a steady climb or descent (or both: a spiral).

    The control surfaces that you name in `controls` determine which equations are solved. In all
    cases, the lift carries the weight, and the thrust balances the drag. The angle of attack and
    the thrust are found from this. Then:

    * With one control (e.g., "Elevator"), the pitching moment about the center of gravity is
      zero.
    * With two controls (e.g., "Elevator" and "Aileron"), the rolling and yawing moments are zero
      too, and the sideslip angle is an additional unknown. A small side force can remain.
    * With three controls (e.g., "Elevator", "Aileron", and "Rudder"), the side force is zero too.
      If little but the fin makes a side force, many sideslip angles come close to this. The one
      that is found can then be large, or jump between similar speeds. Two controls avoid this.
    * With no controls, only the lift and the drag are balanced. This gives the angle of attack
      for a given weight.

    So, for a symmetric airplane in straight flight, one control is enough. Moments that are not
    in the equations are simply left over; see `aero`.

    The thrust acts along the flight path, through the center of gravity. In a turn, the moments
    are not exactly zero, but balance the gyroscopic moments from the inertia in `mass_props`.

    Attributes
    ----------
    op_point : OperatingPoint
        The operating point in trim, with its `alpha_deg` and `beta_deg`, and angular rates `p`,
        `q`, and `r` [rad/s].
    deflections_deg : dict[str, float | np.ndarray]
        The deflection of each control surface in `controls` [deg].
    thrust : float | np.ndarray
        The thrust [N]. Negative if the airplane needs a brake to hold this flight path.
    aero : dict[str, Any]
        The results of the aerodynamics analysis in trim, such as "CL", "CD", and "L".
    airplane : Airplane
        The airplane in trim: with the control deflections, and with the center of gravity as
        its `xyz_ref`.
    static_margin : float | np.ndarray
        The static margin in trim, as a fraction of the mean chord. Positive is stable.

    Examples
    --------
    Trim a glider for level flight at 20 speeds at once:

    >>> trim = asb.Trim(
    >>>     airplane=airplane,
    >>>     op_point=asb.OperatingPoint(velocity=np.linspace(12, 30, 20)),
    >>>     mass_props=mass_props,
    >>>     controls=["Elevator"],
    >>> )
    >>> trim.op_point.alpha_deg, trim.deflections_deg["Elevator"], trim.thrust, trim.aero["CD"]

    Get its dynamic modes in trim:

    >>> aero = asb.AeroBuildup(trim.airplane, trim.op_point).run_with_stability_derivatives()
    >>> asb.get_modes(trim.airplane, trim.op_point, mass_props, aero)

    Find the speed at which it glides best, in an optimization problem (where `airplane` and
    `mass_props` may contain optimization variables too):

    >>> opti = asb.Opti()
    >>> velocity = opti.variable(init_guess=15, lower_bound=8)
    >>> glide_angle = opti.variable(init_guess=-3)
    >>> trim = asb.Trim(
    >>>     airplane=airplane,
    >>>     op_point=asb.OperatingPoint(velocity=velocity),
    >>>     mass_props=mass_props,
    >>>     controls=["Elevator"],
    >>>     flight_path_angle_deg=glide_angle,
    >>>     opti=opti,
    >>> )
    >>> opti.subject_to(trim.thrust == 0)
    >>> opti.maximize(glide_angle)
    >>> sol = opti.solve()
    >>> trim = sol(trim)
    """

    @ImplicitAnalysis.initialize
    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        mass_props: MassProperties,
        controls: Sequence[str],
        *,
        bank_angle_deg: Vectorizable = 0.0,
        flight_path_angle_deg: Vectorizable = 0.0,
        analysis: Callable[..., Any] = AeroBuildup,
        g: float = 9.81,
    ):
        """
        Trim an airplane.

        If no `opti` is given, this raises a RuntimeError if there is no trim, for example since
        the airplane flies too slowly, or since a control surface is too small. A trim that only
        exists beyond stall may not be found.

        Parameters
        ----------
        airplane : Airplane
            The airplane to trim.
        op_point : OperatingPoint
            Gives the velocity and the atmosphere. Can contain arrays, to trim at many speeds or
            altitudes at once. Its sideslip angle is used if there are fewer than two controls.
            Its angle of attack and angular rates are not used, since they follow from the trim.
        mass_props : MassProperties
            The airplane's mass properties, in geometry axes. The moments are taken about its
            center of gravity, not about `airplane.xyz_ref`.
        controls : Sequence[str]
            The names of up to three control surfaces of the airplane that trim it. Their
            deflections in `airplane` are replaced; those of other control surfaces (e.g., flaps)
            are kept.
        bank_angle_deg : Vectorizable
            The bank angle: that of the lift vector, about the flight path. Positive is a turn to
            the right. [degrees]
        flight_path_angle_deg : Vectorizable
            The angle between the flight path and the horizon. Positive is a climb. [degrees]
        analysis : Callable[..., Any]
            The aerodynamics analysis, e.g., `asb.AeroBuildup`, `asb.VortexLatticeMethod`, or
            `asb.AVL`. To set its options, use, e.g.,
            `functools.partial(asb.VortexLatticeMethod, spanwise_resolution=5)`. Analyses
            other than `asb.AeroBuildup` run once for each operating point. `asb.AVL` and
            `asb.NonlinearLiftingLine` do not work with `opti`, and are slow here: a trim can take
            minutes.
        g : float
            Gravitational acceleration. [m/s^2]
        opti
            An asb.Opti environment.

            If provided, adds the unknowns and the equations to that instance, and does not solve
            them. After `sol = opti.solve()`, use `sol(trim)` to get the trimmed state.

            If not provided, solves the equations right away.

            In both cases, the angle of attack stays between -20 and 30 degrees, and the sideslip
            angle and the control deflections between -30 and 30 degrees.
        """
        super().__init__()

        ##### Check the controls
        if isinstance(controls, str):
            controls = [controls]
        available_controls = {
            surface.name
            for wing in airplane.wings
            for xsec in wing.xsecs
            for surface in xsec.control_surfaces
        }
        for name in controls:
            if name not in available_controls:
                raise ValueError(
                    f"The airplane has no control surface named '{name}'. "
                    f"Its control surfaces are: {sorted(available_controls)}."
                )
        if len(controls) > 3 or len(set(controls)) < len(controls):
            raise ValueError(
                f"Give up to three different `controls`, since there is one equation for each: "
                f"pitch, roll, and yaw. Got: {list(controls)}."
            )

        for name, angle in dict(
            bank_angle_deg=bank_angle_deg, flight_path_angle_deg=flight_path_angle_deg
        ).items():
            if not np.is_symbolic(angle) and _onp.any(_onp.abs(angle) >= 90):
                raise ValueError(f"`{name}` must be between -90 and 90 degrees.")

        ##### Initialize
        # Upright in AeroSandbox 5.0. Once, here: its deflected copies below count as warned, as the same wings
        airplane._warn_of_upside_down_wings()
        self.mass_props = mass_props
        self.controls = list(controls)
        self.bank_angle_deg = bank_angle_deg
        self.flight_path_angle_deg = flight_path_angle_deg
        self.analysis = analysis
        self.g = g

        ##### Set up the unknowns
        n = max(
            np.length(x)
            for x in (op_point, mass_props, bank_angle_deg, flight_path_angle_deg)
        )
        unknowns = ["alpha_deg", *self.controls] + (
            ["beta_deg"] if len(controls) >= 2 else []
        )

        init_guess = 0.0 if n == 1 else _onp.zeros(n)
        lower_bound = {name: -20 if name == "alpha_deg" else -30 for name in unknowns}
        upper_bound = {name: 30 for name in unknowns}

        ##### Solve
        if self.opti_provided:
            solution = {
                name: self.opti.variable(
                    init_guess=init_guess,
                    scale=5,
                    lower_bound=lower_bound[name],
                    upper_bound=upper_bound[name],
                )
                for name in unknowns
            }
            self._set_state(airplane, op_point, solution)
            self.opti.subject_to([error == 0 for error in self._get_errors()])
            return

        def get_errors(x):  # `x` has the shape (n, len(unknowns))
            self._set_state(
                airplane,
                op_point,
                {
                    name: x[:, i] if n > 1 else float(x[0, i])
                    for i, name in enumerate(unknowns)
                },
            )
            errors = self._get_errors()
            if np._is_symbolic(errors, recursive=True):
                raise ValueError(
                    "The inputs contain optimization variables, so pass `opti` too: "
                    "`asb.Trim(..., opti=opti)`."
                )
            return _onp.stack(
                [_onp.broadcast_to(error, (n,)) for error in errors], axis=1
            )

        has_warned = False
        functions = {}  # CasADi's Jacobian, made once

        def get_jacobian(x, errors):
            nonlocal has_warned
            if not isinstance(analysis, (AVL, NonlinearLiftingLine)):
                try:
                    return self._get_jacobian(airplane, op_point, unknowns, x)
                except (
                    Exception
                ):  # Such as `_dual.NoValue`, for code that needs plain numbers
                    pass
                try:
                    return self._get_jacobian(
                        airplane, op_point, unknowns, x, "casadi", functions
                    )
                except Exception as error:
                    method = _get_own_airfoil_method(error)
                    if method is None and type(analysis) in (
                        AeroBuildup,
                        LiftingLine,
                        VortexLatticeMethod,
                    ):  # These have exact derivatives, unless an airfoil's own method needs numbers
                        raise
                    if method is not None and not has_warned:
                        has_warned = True
                        warnings.warn(
                            f"{method} needs numbers, so finite differences give the Jacobian of `Trim`; write it "
                            "with np.where() for an exact one.",
                            stacklevel=4,
                        )
            # Differences for black boxes: AVL, `NonlinearLiftingLine`, whose solver needs numbers, or an airfoil's
            # own method that needs numbers
            step = 0.01  # [deg]; large enough for AVL, whose output is rounded
            return _onp.stack(
                [
                    (get_errors(x + step * direction) - errors) / step
                    for direction in _onp.eye(len(unknowns))
                ],
                axis=2,
            )

        # The Levenberg-Marquardt method, for all operating points at once, but with separate steps
        # and damping for each, so that one without a trim does not hold up the others. Between
        # rejected steps, Broyden's method updates the Jacobian, which saves runs of the analysis.
        x = _onp.zeros((n, len(unknowns)))
        errors = get_errors(x)
        analysis = self.analysis(airplane=self.airplane, op_point=self.op_point)
        jacobian = get_jacobian(x, errors)
        damping = _onp.full(n, 1e-6)
        initial_lift_slope = jacobian[:, 0, 0]
        tolerance = 3e-5 if isinstance(analysis, AVL) else 1e-6  # AVL rounds its output

        if self.controls and _onp.all(
            _onp.abs(jacobian[:, 1, 1 : len(self.controls) + 1]) < 1e-5
        ):  # [1/deg]
            raise ValueError(
                f"The `controls` {self.controls} do not change the pitching moment, so they cannot "
                f"trim the airplane. Include one that does, such as an elevator."
            )

        def get_size(errors):
            return _onp.linalg.norm(errors, axis=1)

        for _ in range(50):
            is_active = (get_size(errors) > tolerance) & (damping < 1e3)
            if not _onp.any(is_active):
                break
            transposed = jacobian.transpose(0, 2, 1)
            normal_matrix = transposed @ jacobian
            step = -_onp.linalg.solve(
                normal_matrix
                + _onp.eye(len(unknowns))
                * (damping[:, None, None] * normal_matrix + 1e-20),
                transposed @ errors[:, :, None],
            )[:, :, 0]
            new_x = _onp.clip(
                x + _onp.clip(step, -10, 10),
                list(lower_bound.values()),
                list(upper_bound.values()),
            )
            new_errors = get_errors(new_x)
            step = new_x - x

            is_better = get_size(new_errors) < 0.99 * get_size(errors)
            jacobian = jacobian + (
                (new_errors - errors)[:, :, None] - jacobian @ step[:, :, None]
            ) @ step[:, None, :] / (_onp.sum(step**2, axis=1) + 1e-30).reshape(
                -1, 1, 1
            )
            x = _onp.where(is_better[:, None], new_x, x)
            errors = _onp.where(is_better[:, None], new_errors, errors)
            damping = _onp.where(is_better, damping / 10, damping * 10)
            if _onp.any(is_active & ~is_better):
                jacobian = get_jacobian(x, errors)

        errors = get_errors(x)  # Also sets the state

        ##### Check the solution
        is_trimmed = get_size(errors) <= tolerance
        if not _onp.all(is_trimmed):
            i = _onp.argmin(is_trimmed)
            errors, x = errors[i], x[i]
            velocity = float(_onp.broadcast_to(op_point.velocity, (n,))[i])
            state = ", ".join(f"{k} = {v:.1f} deg" for k, v in zip(unknowns, x))
            names = ["lift", "pitching moment", "rolling moment", "yawing moment"]
            remaining = ", ".join(
                f"{k}: {v:.2g}" for k, v in zip([*names, "side force"], errors)
            )

            if errors[0] < -1e-3 and jacobian[i, 0, 0] < 0.5 * initial_lift_slope[i]:
                cause = "The lift is too low: the airplane flies too slowly for its weight (stall)."
            elif len(self.controls) == 3 and _onp.all(_onp.abs(errors) < 1e-3):
                cause = (
                    "The side force hardly depends on the sideslip angle, so it cannot be removed. "
                    "With two `controls` instead of three, it is allowed to remain."
                )
            else:
                cause = (
                    "Deflections of up to 30 degrees cannot balance the airplane: a control surface "
                    "is too small, or the center of gravity is too far from the neutral point."
                )

            raise RuntimeError(
                f"Found no trim for {n - is_trimmed.sum()} of {n} operating point(s), first at "
                f"velocity = {velocity:.4g} m/s.\n{cause}\n"
                f"The closest state is {state}. There, the errors, as coefficients, are "
                f"{remaining}."
            )

    def _get_jacobian(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        unknowns: list[str],
        x: _onp.ndarray,
        method: str = "dual",
        functions: dict | None = None,
    ) -> _onp.ndarray:
        """
        Get the derivatives of the errors by the unknowns, exact, of the shape (operating point, error, unknown).

        With `method="dual"`, by one run on numbers with their derivatives (see `aerosandbox.numpy._dual`). With
        `method="casadi"`, by CasADi's forward mode, at changes that stand for zeros. Each direction changes one unknown
        at all operating points, which are independent. This sets the state, so set it again afterwards. CasADi's
        Jacobian is a function of x, which is kept in `functions`, if given, for the next calls.
        """
        n, m = len(x), len(unknowns)
        if method == "casadi" and functions:
            return functions["jacobian"](x)
        if method == "dual":
            changes = [_dual.make(0.0, direction) for direction in _onp.eye(m)]
            inputs = x
        else:
            changes = cas.MX.sym("changes", m)
            inputs = cas.MX.sym("x", n, m)
        self._set_state(
            airplane,
            op_point,
            {
                name: (inputs[:, i] if n > 1 else inputs[0, i]) + changes[i]
                for i, name in enumerate(unknowns)
            },
        )
        errors = self._get_errors()
        if method == "dual":
            return _onp.stack(
                [
                    _onp.broadcast_to(_dual.tangent_of(e, m).reshape(m, -1), (m, n))
                    for e in errors
                ],
                axis=1,
            ).transpose(2, 1, 0)
        errors = cas.vertcat(*[cas.MX(e) * cas.DM.ones(n) for e in errors])
        jacobian = cas.jtimes(errors, changes, cas.DM.eye(m))
        jacobian = cas.Function("jacobian", [inputs, changes], [jacobian])
        get = lambda x: (
            _onp.array(jacobian(x, _onp.zeros(m))).reshape(-1, n, m).transpose(1, 0, 2)
        )
        if functions is not None:
            functions["jacobian"] = get
        return get(x)

    def _set_state(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        solution: dict[str, Vectorizable],
    ) -> None:
        """
        Set the attributes that describe the flight condition, for given values of the unknowns.
        """
        self.deflections_deg = {name: solution[name] for name in self.controls}
        self.airplane = airplane.with_control_deflections(
            deflections_deg=self.deflections_deg
        )
        self.airplane.xyz_ref = list(self.mass_props.xyz_cg)

        self.op_point = op_point.copy()
        self.op_point.alpha_deg = solution["alpha_deg"]
        self.op_point.beta_deg = solution.get("beta_deg", op_point.beta_deg)

        # In a steady turn, the airplane rotates about the vertical, which is in wind axes:
        turn_rate = self.g * np.tand(self.bank_angle_deg) / op_point.velocity  # [rad/s]
        down = (
            -np.sind(self.flight_path_angle_deg),
            np.cosd(self.flight_path_angle_deg) * np.sind(self.bank_angle_deg),
            np.cosd(self.flight_path_angle_deg) * np.cosd(self.bank_angle_deg),
        )
        self.op_point.p, self.op_point.q, self.op_point.r = self.op_point.convert_axes(
            *[turn_rate * component for component in down],
            from_axes="wind",
            to_axes="body",
        )

        self.aero = self._run_analysis(lambda analysis: analysis.run())
        self.thrust = self.aero["D"] + self.mass_props.mass * self.g * np.sind(
            self.flight_path_angle_deg
        )

    def _get_errors(self) -> list[Vectorizable]:
        """
        Get the errors of the equations, as coefficients (e.g., of `CL`), which are zero in trim.
        """
        weight = self.mass_props.mass * self.g
        lift = (
            weight * np.cosd(self.flight_path_angle_deg) / np.cosd(self.bank_angle_deg)
        )

        ### Gyroscopic moments, in body axes. (The mass properties are in geometry axes.)
        p, q, r = self.op_point.p, self.op_point.q, self.op_point.r
        mass = self.mass_props
        H_x = mass.Ixx * p - mass.Ixy * q + mass.Ixz * r
        H_y = -mass.Ixy * p + mass.Iyy * q - mass.Iyz * r
        H_z = mass.Ixz * p - mass.Iyz * q + mass.Izz * r

        qS = self.op_point.dynamic_pressure() * self.airplane.s_ref
        b = self.airplane.b_ref
        c = self.airplane.c_ref

        errors = [
            (self.aero["L"] - lift) / qS,
            (self.aero["m_b"] - (r * H_x - p * H_z)) / (qS * c),
            (self.aero["l_b"] - (q * H_z - r * H_y)) / (qS * b),
            (self.aero["n_b"] - (p * H_y - q * H_x)) / (qS * b),
            self.aero["Y"] / qS,
        ]
        n_errors = {0: 1, 1: 2, 2: 4, 3: 5}[len(self.controls)]
        return errors[:n_errors]

    def _run_analysis(self, run: Callable[[Any], dict[str, Any]]) -> dict[str, Any]:
        """
        Run the aerodynamics analysis: once for each operating point, if it does not take arrays.
        """
        analysis = self.analysis(airplane=self.airplane, op_point=self.op_point)

        if self.opti_provided and isinstance(analysis, (AVL, NonlinearLiftingLine)):
            raise ValueError(
                f"{type(analysis).__name__} does not work within an optimization problem. "
                f"Use another `analysis`, or do not pass `opti`."
            )

        n = max(len(self.op_point), len(self.mass_props))
        if n == 1 or isinstance(analysis, AeroBuildup):
            return run(analysis)

        def get_item(x, i):
            return x[i] if np.length(x) > 1 else x

        results = []
        for i in range(n):
            airplane = self.airplane.with_control_deflections(
                deflections_deg={
                    name: get_item(x, i) for name, x in self.deflections_deg.items()
                }
            )
            airplane.xyz_ref = [get_item(x, i) for x in self.airplane.xyz_ref]
            op_point = self.op_point.get_new_instance_with_state(
                {key: get_item(x, i) for key, x in self.op_point.state.items()}
            )
            results.append(run(self.analysis(airplane=airplane, op_point=op_point)))

        def is_numeric(value):  # Not, e.g., the results of single wings
            return (
                np.is_symbolic(value)
                or _dual.contains(value)
                or _onp.asarray(value).dtype.kind in "fi"
            ) and np.length(value) in (1, 3)

        def stack(values):
            if np.length(values[0]) == 3:  # A vector, such as "F_g"
                return _VectorList(
                    stack([value[i] for value in values]) for i in range(3)
                )
            return np.array([np.reshape(value, -1)[0] for value in values])

        return {
            key: stack([result[key] for result in results])
            for key, value in results[0].items()
            if is_numeric(value)
        }

    @property
    def static_margin(self) -> float | np.ndarray:
        """
        The static margin in trim, as a fraction of `airplane.c_ref`. Positive is stable.

        This runs the aerodynamics analysis again. It does not work with
        `asb.AeroelasticAnalysis`, which has no derivatives.
        """

        def run(analysis):
            if not hasattr(analysis, "run_with_stability_derivatives"):
                raise NotImplementedError(
                    f"{type(analysis).__name__} has no derivatives, so there is no static margin. "
                    f"Use another analysis, such as `asb.LiftingLine`."
                )
            return analysis.run_with_stability_derivatives(
                alpha=True, beta=False, p=False, q=False, r=False
            )

        aero = self.aero if "Cma" in self.aero else self._run_analysis(run)
        return -aero["Cma"] / aero["CLa"]
