import copy
import functools
import types
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as _onp

import aerosandbox.numpy as np
from aerosandbox.aerodynamics import AVL, AeroBuildup, NonlinearLiftingLine
from aerosandbox.aerodynamics.aero_3D.stability_derivatives import _is_local, _warn_of_differences
from aerosandbox.common import (
    ImplicitAnalysis,
    _broadcast_batches,
    _find_in,
    _solve_with_numbers,
    _has_pandas,
    _is_captured,
    _made_about_reference,
    _runs_on_batches,
    _solve_at_reference,
    _solve_later,
    _without_pandas,
)
from aerosandbox.numpy._dispatch import check_at_solution, jacobian_of
from aerosandbox.numpy.calculus import _find_root_near
from aerosandbox.numpy._unsolved import NoValueYet
from aerosandbox.optimization.opti import Opti
from aerosandbox.geometry import Airplane
from aerosandbox.modeling.black_box import _recording_jacobians
from aerosandbox.numpy.typing import Array, Vectorizable
from aerosandbox.performance import OperatingPoint
from aerosandbox.performance.operating_point import _is_same
from aerosandbox.weights import MassProperties

if TYPE_CHECKING:
    from aerosandbox.dynamics.flight_dynamics.linearized_flight import LinearizedFlight


def _get_jacobian_of_points(f: Callable, x: _onp.ndarray) -> _onp.ndarray:
    """
    Return the Jacobian [point, error, unknown] of the errors `f(x)` [point, error] by the unknowns `x` [point, unknown], of
    which each point depends only on its own row: exact, in one run on numbers that carry their derivatives (see
    `aerosandbox.numpy._dual`), along each unknown of all points at once.
    """
    from aerosandbox.numpy import _dual

    n, m = x.shape
    tangent = _onp.zeros((m, n, m))
    for j in range(m):
        tangent[j, :, j] = 1
    errors = f(_dual.make(x, tangent))
    return _onp.moveaxis(_dual.tangent_of(errors, m), 0, -1)


class Trim(ImplicitAnalysis):
    """
    Finds the angle of attack, control deflections, and thrust at which an airplane flies steadily.

    By default, this is level, straight flight. With a bank angle, it is a steady (coordinated)
    turn, and with a flight path angle, a steady climb or descent (or both: a spiral). With a
    given thrust instead (0 for a glide), the flight path angle is found.

    With `turning=False`, a bank angle is a straight flight instead: the side force balances the part of the weight along
    the wings, with three controls (elevator, aileron, rudder) and the sideslip angle found, as with one engine out. With
    `bank_angle_deg=None` as well, the bank angle is found instead of the sideslip angle, which `op_point` gives: 0 for
    flight without sideslip, or that of a slip to land in a crosswind.

    The control surfaces that you name in `controls` determine which equations are solved. In all
    cases, the lift carries the weight, and the thrust balances the drag. The angle of attack and
    the thrust (or the flight path angle) are found from this. Then:

    * With one control (e.g., "Elevator"), the pitching moment about the center of gravity is
      zero.
    * With two controls (e.g., "Elevator" and "Aileron"), the rolling and yawing moments are zero
      too, and the sideslip angle is an additional unknown. A small side force can remain: `Trim` warns of it.
    * With three controls (e.g., "Elevator", "Aileron", and "Rudder"), the side force is zero too.
      If little but the fin makes a side force, many sideslip angles come close to this. The one
      that is found can then be large, or jump between similar speeds. Two controls avoid this.
    * With no controls, only the lift and the drag are balanced. This gives the angle of attack
      for a given weight.

    So, for a symmetric airplane in straight flight, one control is enough. Moments that are not
    in the equations are simply left over; see `aero`, which holds those of the air only. `Trim` warns of a side force
    that is left over, and where the thrust of `propulsors` has a moment that no control balances, such as with one
    engine out and one control: with numbers at once, in an optimization at its solution.

    A control surface with `deflection_limits_deg` may not reach the deflection that the trim needs: `Trim` warns where
    one is beyond them (on either side of a surface that is not symmetric, and added to the others on its hinge, such as
    a flap's), also at once with numbers and in an optimization at its solution, where `sol.validity_report()` lists it. It adds no bounds: to hold a surface within its
    limits in an optimization, constrain it, as in `opti.subject_to(trim.deflections_deg["Elevator"] >= -25)`.
    `asb.review(trim.airplane, trim.op_point, mass_props)` shows how far each can still move.

    The thrust acts along the flight path, through the center of gravity, or with `propulsors`, along their axes
    through their centers, as from an engine above the wing or with one engine out. In a turn, the moments are not
    exactly zero, but balance the gyroscopic moments from the inertia in `mass_props`.

    Attributes
    ----------
    op_point : OperatingPoint
        The operating point in trim, with its `alpha_deg` and `beta_deg`, and angular rates `p`,
        `q`, and `r` [rad/s].
    deflections_deg : dict[str, float | np.ndarray]
        The deflection of each control surface in `controls` [deg].
    thrust : float | np.ndarray
        The thrust [N]. Negative if the airplane needs a brake to hold this flight path.
    flight_path_angle_deg : float | np.ndarray
        The flight path angle [deg]: as given, or as found from the given `thrust`.
    bank_angle_deg : float | np.ndarray
        The bank angle [deg]: as given, or as found with `bank_angle_deg=None`.
    aero : dict[str, Any]
        The results of the aerodynamics analysis in trim, such as "CL", "CD", and "L". They are those of the
        air only, without the thrust.
    airplane : Airplane
        The airplane in trim: with the control deflections, and with the center of gravity as
        its `xyz_ref`.
    static_margin : float | np.ndarray
        The static margin in trim, as a fraction of the mean chord, local. Positive is stable. Over a
        range of angles of attack, as to hold in an optimization: `get_static_margin(alpha_step_deg=2)`.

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

    With `thrust=0` instead, it glides, and `trim.flight_path_angle_deg` is the glide angle.

    Get its dynamic modes in trim, at each speed (see `linearize()`):

    >>> trim.linearize().modes()

    Find the speed at which it glides best, in an optimization problem (where `airplane` and
    `mass_props` may contain optimization variables too):

    >>> opti = asb.Opti()
    >>> velocity = opti.variable(init_guess=15, lower=8)
    >>> trim = asb.Trim(
    >>>     airplane=airplane,
    >>>     op_point=asb.OperatingPoint(velocity=velocity),
    >>>     mass_props=mass_props,
    >>>     controls=["Elevator"],
    >>>     thrust=0,  # (Its `Opti` is found from `velocity`)
    >>> )
    >>> opti.maximize(trim.flight_path_angle_deg)
    >>> sol = opti.solve()
    >>> trim = sol(trim)
    """

    _private_data = ("_required_thrust", "_unknowns")  # What files hold of these; see `AeroSandboxObject`
    propulsors: dict[str, Vectorizable] | None = None  # Also for trims saved before it was an argument
    turning: bool = True  # The same

    @ImplicitAnalysis.initialize
    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        mass_props: MassProperties,
        controls: Sequence[str],
        *,
        bank_angle_deg: Vectorizable | None = 0.0,
        turning: bool = True,
        flight_path_angle_deg: Vectorizable | None = None,
        thrust: Vectorizable | None = None,
        analysis: Callable[..., Any] = AeroBuildup,
        g: float = 9.81,
        propulsors: dict[str, Vectorizable] | None = None,
        opti: Opti | None = None,
    ):
        """
        Trim an airplane.

        If no `opti` is given, this raises a `Trim.TrimError` (a RuntimeError) if there is no trim,
        for example since the airplane flies too slowly, or since a control surface is too small.
        Its `trim` holds the trims of the other operating points, with NaN for those without one.
        (The points of a batch are trimmed together, each as it is trimmed alone: their trims are those of single
        points, to rounding.)
        A trim that only exists beyond stall may not be found. In an optimization, a trim can end beyond stall, where a
        second angle of attack gives the same lift: limit `trim.op_point.alpha_deg` at the slowest speed.

        Parameters
        ----------
        airplane : Airplane
            The airplane to trim.
        op_point : OperatingPoint
            Gives the velocity and the atmosphere. Can contain arrays, to trim at many speeds or
            altitudes at once. Its sideslip angle is used if there are fewer than two controls, or with
            `bank_angle_deg=None`; else the trim finds it. Its angle of attack is not used, and its angular rates are
            set by the trim (those of a turn), since they follow from it. A sideslip angle or rates that the trim would
            so replace, given and not 0 (beyond 1e-6 deg or deg/s), or a variable of the optimization, raise an error,
            unless they are still those that a trim found (of `trim.op_point`, also at another speed).

            The batch can have any shape, such as (N, M) for a grid of speeds and altitudes: the
            arrays of `op_point`, of `mass_props`, of `bank_angle_deg`, `flight_path_angle_deg` and `thrust`, and the
            deflections of the airplane's other control surfaces (such as a flap of shape (2, 1), from
            `airplane.with_control_deflections()`) broadcast together, as in NumPy. Each result then has the shape of
            the batch, and vectors, such as `aero["F_g"]`, have their x, y, z after it. Scalars give results without batch axes, and a batch of one keeps its axis.
            `asb.AeroBuildup`, `asb.VortexLatticeMethod` and `asb.LiftingLine` run once for the whole batch, with the
            deflections of the trim, which differ from point to point; other analyses once for each point of it.
        mass_props : MassProperties
            The airplane's mass properties, in geometry axes. The moments are taken about its
            center of gravity, not about `airplane.xyz_ref`.
        controls : Sequence[str]
            The names of up to three control surfaces of the airplane that trim it. Their
            deflections in `airplane` are replaced; those of other control surfaces (e.g., flaps)
            are kept.
        bank_angle_deg : Vectorizable | None
            The bank angle: that of the lift vector, about the flight path. Positive is a turn to
            the right, or with `turning=False`, the right wing down. None: found, with
            `turning=False` and three `controls`, at the sideslip angle of `op_point` (0 by
            default, or that of a slip). [degrees]
        turning : bool
            If True (the default), the flight with a bank angle is a steady coordinated turn. If
            False, it is straight: no turn rate, and the side force (of the air, and of the thrust)
            balances the part of the weight along the wings, as with one engine out, or in a
            sideslip to land in a crosswind. Then give three `controls`, so that the side force is
            in the equations, unless the wings are level.
        flight_path_angle_deg : Vectorizable | None
            The angle between the flight path and the horizon. Positive is a climb. 0 if neither
            this nor `thrust` is given. [degrees]
        thrust : Vectorizable | None
            The thrust, to find the flight path angle instead: 0 for a glide, or minus the drag
            that the analysis leaves out. Give this or `flight_path_angle_deg`, not both. [N]
        analysis : Callable[..., Any]
            The aerodynamics analysis, e.g., `asb.AeroBuildup`, `asb.VortexLatticeMethod`, or
            `asb.AVL`. To set its options, use, e.g.,
            `functools.partial(asb.VortexLatticeMethod, spanwise_resolution=5)`, or for a
            finer model of a small airplane, `functools.partial(asb.AeroBuildup, model_size="medium")`. `Trim` calls it as
            `analysis(airplane=..., op_point=...)`, and reads from the dict that its `run()` returns
            "L", "D" and "Y" (the forces along the wind axes) [N], and "l_b", "m_b" and "n_b" (the
            moments about the body axes, about the center of gravity) [N m]. It gives the center of gravity as
            `airplane.xyz_ref`; an analysis with an `xyz_ref` of its own, as from a `functools.partial`, it makes again
            with `xyz_ref=` the center of gravity, so that its moments and its rotation are about it. `get_static_margin()`
            also reads "CL" and "Cm" with `alpha_step_deg`, and else calls
            `run_with_stability_derivatives(alpha=True, beta=False, p=False, q=False, r=False)` and
            reads "CLa" and "Cma". Its derivatives are taken through the analysis, so one of yours
            should use `aerosandbox.numpy`; one that needs numbers gets differences, with a
            warning. `asb.AeroBuildup` and its subclasses, and analyses whose `run()` takes a batch as those of AeroSandbox
            do, run once for the batch; others, such as `asb.AVL` and `asb.NonlinearLiftingLine`, which solve one point
            at a time, and one of yours, once for each operating point. `asb.AVL` and `asb.NonlinearLiftingLine` do
            not work with `opti`, and are slow here: a trim can take minutes.
        g : float
            Gravitational acceleration. [m/s^2]
        propulsors : dict[str, Vectorizable] | None
            The propulsors of the airplane that give the thrust, by name, each with its share of it: such as
            `{"Left": 0.5, "Right": 0.5}`, or `{"Left": 1.0}` with the right engine out. The shares are weights, which
            are divided by their sum. The thrust of each acts at its `xyz_c`, along its `xyz_normal` (towards the nose
            by default), so that its moment about the center of gravity is in the balance, and its part across the
            flight path carries some of the weight (or the side force). A symmetric propulsor and its mirror image
            share one name, and its share; two other propulsors of one name raise an error. If None (the default), the thrust acts along the flight path, through the
            center of gravity. `trim.thrust` is the sum of the thrusts.
        opti : Opti | None
            The optimization problem to add the unknowns and the equations to, by keyword. Found from
            the variables in the other arguments, so needed only where they have none. Then this does
            not solve them: after `sol = opti.solve()`, use `sol(trim)` to get the trimmed state.
            Without one, the trim is solved at once.

            If not provided, solves the equations right away.

            In both cases, the angle of attack stays between -20 and 30 degrees, the sideslip
            angle and the control deflections between -30 and 30 degrees, and a flight path angle
            that is found between -89 and 89 degrees.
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

        if propulsors is not None:
            self._check_propulsors(airplane, propulsors)

        if flight_path_angle_deg is not None and thrust is not None:
            raise ValueError(
                "Give `flight_path_angle_deg` or `thrust`, not both: from the thrust, the flight path angle is found."
            )
        if bank_angle_deg is None and (turning or len(controls) != 3):
            raise ValueError(
                "To find the bank angle (`bank_angle_deg=None`), give `turning=False` and three `controls`: in a turn, "
                "the bank sets the turn rate, and the side force must be among the equations."
            )
        if not turning and bank_angle_deg is not None and len(controls) < 3:
            is_level = not np.is_symbolic(bank_angle_deg) and _onp.all(_onp.asarray(np.get_value(bank_angle_deg)) == 0)
            if not is_level:
                raise ValueError(
                    "A straight flight with a bank (`turning=False`) needs three `controls`, such as an elevator, an "
                    "aileron and a rudder: its side force balances the part of the weight along the wings, and with "
                    f"fewer, that equation is left out. Got {list(controls)}. Name three, or level the wings "
                    "(`bank_angle_deg=0`)."
                )
        given_bank_deg = bank_angle_deg
        if bank_angle_deg is None:
            bank_angle_deg = 0.0  # The initial guess
        given_angle_deg = flight_path_angle_deg
        if flight_path_angle_deg is None:
            flight_path_angle_deg = 0.0  # The initial guess, if the thrust is given

        for name, angle in dict(
            bank_angle_deg=bank_angle_deg, flight_path_angle_deg=flight_path_angle_deg
        ).items():
            if not np.is_symbolic(angle) and _onp.any(
                _onp.abs(np.get_value(angle)) >= 90
            ):
                raise ValueError(f"`{name}` must be between -90 and 90 degrees.")

        # Columns of pandas, as arrays: the analyses index them by position, and pandas can't hold their derivatives
        if _has_pandas(op_point):
            op_point = op_point._map_inputs(_without_pandas)
        if any(hasattr(v, "to_numpy") for v in vars(mass_props).values()):
            mass_props = mass_props.copy()
            mass_props.__dict__.update({k: _without_pandas(v) for k, v in vars(mass_props).items()})

        # What the trim finds of the operating point replaces what it gives: a sideslip angle or angular rates known not
        # to be 0, beyond rounding, or a variable of the problem that is no trim's, would be lost without a word. Not
        # those still of the trim whose operating point this is (`_flight_path`), also in copies, at another speed, in
        # files, from `sol()` or an index of its batch.
        kept = op_point._of_trim()
        kept = {} if kept is None else dict(zip((name for _, name in op_point._inputs()), kept.inputs))
        replaced = ["p", "q", "r"] + (["beta_deg"] if len(controls) >= 2 and given_bank_deg is not None else [])
        for name in replaced:
            value = getattr(op_point, name)
            # 1e-6 deg or deg/s: far below what changes a load, far above the rounding of a trim's numbers
            tolerance = 1e-6 if name == "beta_deg" else _onp.radians(1e-6)
            if name in kept and _is_among(value, kept[name], tolerance):
                continue
            if np.is_symbolic(value):
                variables = {v.array.node: v for v in self.opti._variables if v.array is not None}
                variable = variables.get(getattr(value, "node", None))
                is_lost = variable is not None and not variable.is_state
            else:
                is_lost = bool(_onp.any(_onp.abs(_onp.asarray(np.get_value(value), dtype=float)) > tolerance))
            if is_lost:
                raise ValueError(_replaced_input(name, value, list(controls)))

        ##### Initialize
        self.mass_props = mass_props
        self.controls = list(controls)
        self.bank_angle_deg = bank_angle_deg
        self.turning = turning
        self.flight_path_angle_deg = flight_path_angle_deg
        self._required_thrust = thrust
        self.propulsors = None if propulsors is None else dict(propulsors)
        self.analysis = analysis
        self.g = g

        ##### Set up the unknowns
        shape = self._get_batch_shape(op_point, airplane)
        n = int(_onp.prod(shape))
        unknowns = (
            ["alpha_deg", *self.controls]
            + (["beta_deg"] if len(controls) >= 2 and given_bank_deg is not None else [])
            + ([] if given_bank_deg is not None else ["bank_angle_deg"])
            + ([] if thrust is None else ["flight_path_angle_deg"])
        )
        self._unknowns = unknowns

        init_guess = 0.0 if shape == () else _onp.zeros(shape)
        upper_bound = {
            name: 89 if name in ("flight_path_angle_deg", "bank_angle_deg") else 30 for name in unknowns
        }
        lower_bound = {
            name: -20 if name == "alpha_deg" else -x for name, x in upper_bound.items()
        }

        ##### Solve
        def add_to_opti():
            with self.opti._adding_states():  # (For `OptiSol.explain()`)
                solution = {
                    name: self.opti.variable(
                        init_guess=init_guess,
                        scale=5,
                        lower=lower_bound[name],
                        upper=upper_bound[name],
                        name=name,
                    )
                    for name in unknowns
                }
                self._set_state(airplane, op_point, solution)
                self.opti.subject_to([error == 0 for error in self._get_errors()])
                self._check_what_is_left_over()
                self._check_throw()

        inputs = (
            airplane,
            op_point,
            mass_props,
            given_bank_deg,
            given_angle_deg,
            thrust,
            g,
            propulsors,
        )
        library = _find_in(inputs, np.library_of)
        is_traced = library == "jax" and _find_in(
            inputs, lambda x: np.is_symbolic(x) or None
        )
        if (
            self.opti_provided or is_traced
        ):  # By JAX, so the values are known only later
            add_to_opti()
            return

        get_errors = functools.partial(self._get_errors_at, airplane, op_point)
        # Exact derivatives, except for AVL, another program, and analyses or airfoil methods that need numbers
        example = analysis(airplane=airplane, op_point=op_point)
        is_exact = getattr(
            example, "_has_exact_derivatives", lambda: not isinstance(example, AVL)
        )()
        # Analyses of the user's may need numbers. Those of AeroSandbox take numbers with derivatives.
        black_box = None
        if not type(example).__module__.startswith("aerosandbox."):
            black_box = f"{type(example).__name__}.run()"

        used = {}  # For black boxes with `jacobian`, to compare it with differences if there is no trim

        def get_exact_jacobian(get_errors, x):
            """The exact Jacobian, or None if the analysis needs numbers. Then, differences, with a warning."""
            nonlocal is_exact
            try:
                with _recording_jacobians(used):
                    return _get_jacobian_of_points(get_errors, x)
            except NoValueYet as error:
                _warn_of_differences(
                    error, "Jacobian in `Trim`", black_box=black_box
                )
                is_exact = False
                return None

        def get_jacobian(x, errors, get_errors=get_errors):
            if is_exact and (jacobian := get_exact_jacobian(get_errors, x)) is not None:
                return jacobian
            step = 0.01  # [deg]; large enough for AVL, whose output is rounded
            return _onp.stack(
                [
                    (get_errors(x + step * direction) - errors) / step
                    for direction in _onp.eye(len(unknowns))
                ],
                axis=2,
            )

        # The Levenberg-Marquardt method, for all operating points at once, but with separate steps
        # and damping for each, so that one without a trim does not hold up the others. A point that
        # is done stays as it is. Between rejected steps, Broyden's method updates the Jacobian,
        # which saves runs of the analysis; after one, the point gets its exact Jacobian. So each point takes the
        # steps that it takes alone, and a point without a trim changes no other: the batch shares only the runs.
        x = _onp.zeros((n, len(unknowns)))
        if library in ("torch", "jax", "unsolved", "dual"):
            # Solve with numbers, and then differentiate the equations. (Unknowns here are of an outer problem, such as of
            # `np.gradient_of()`: they have no `Opti` of their own. Their numbers are known where it evaluates them.)
            controls = self.controls  # Not `self` in `solve()`, whose step would keep this trim, and itself, alive

            def solve(numbers):
                *inputs, mass_props, given_bank_deg, given_angle_deg, thrust, g, propulsors = numbers
                trim = Trim(
                    *inputs,
                    mass_props,
                    controls,
                    bank_angle_deg=given_bank_deg,
                    turning=turning,
                    flight_path_angle_deg=given_angle_deg,
                    thrust=thrust,
                    analysis=analysis,
                    g=g,
                    propulsors=propulsors,
                )
                solution = {
                    "alpha_deg": trim.op_point.alpha_deg,
                    "beta_deg": trim.op_point.beta_deg,
                    "flight_path_angle_deg": trim.flight_path_angle_deg,
                    "bank_angle_deg": trim.bank_angle_deg,
                    **trim.deflections_deg,
                }
                x = _onp.stack(
                    [_onp.broadcast_to(solution[i], shape).reshape(n) for i in unknowns], 1
                )
                jacobian = None
                if is_exact:
                    jacobian = get_exact_jacobian(
                        functools.partial(trim._get_errors_at, *inputs), x
                    )
                if jacobian is None:
                    step = 0.01  # [deg]
                    differences = [
                        trim._get_errors_at(*inputs, x + step * direction)
                        - trim._get_errors_at(*inputs, x - step * direction)
                        for direction in _onp.eye(len(unknowns))
                    ]
                    jacobian = _onp.stack(differences, axis=2) / (2 * step)
                return x, jacobian

            if _is_captured(inputs):  # In a CUDA graph: from the trim at the reference, in a fixed number of steps
                start, jacobian = _solve_at_reference(inputs, solve, "Trim")
                x = _find_root_near(get_errors, start, _onp.linalg.inv(jacobian), scale=180 / _onp.pi)  # [deg]
                # One change of each unknown for all points, which do not depend on one another
                jacobian = jacobian_of(lambda change: get_errors(x + change), _onp.zeros(len(unknowns)), like=x)
            elif library == "unsolved" or _find_in(inputs, lambda x: np.is_symbolic(x) or None):  # Or in `torch.vmap()`
                m = len(unknowns)
                x, jacobian = _solve_later(inputs, solve, ((n, m), (n, m, m)))
            else:
                x, jacobian = _solve_with_numbers(inputs, solve)

            # On a copy, since derivatives may run it again later (see `np.differentiate_root()`), of a copy of the trim as it
            # is now, which stores no results: they would keep it alive through PyTorch's graph. Then the state of the root
            given = copy.copy(self)

            def get_errors_of_copy(x):
                return copy.copy(given)._get_errors_at(airplane, op_point, x)

            get_errors(np.differentiate_root(get_errors_of_copy, x, jacobian=jacobian))
            return

        errors = get_errors(x)
        jacobian = get_jacobian(x, errors)
        damping = _onp.full(n, 1e-6)
        initial_lift_slope = jacobian[:, 0, 0]
        analysis = self.analysis(airplane=self.airplane, op_point=self.op_point)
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

            is_better = is_active & (get_size(new_errors) < 0.99 * get_size(errors))
            updated = jacobian + (
                (new_errors - errors)[:, :, None] - jacobian @ step[:, :, None]
            ) @ step[:, None, :] / (_onp.sum(step**2, axis=1) + 1e-30).reshape(-1, 1, 1)
            jacobian = _onp.where(is_active[:, None, None], updated, jacobian)
            x = _onp.where(is_better[:, None], new_x, x)
            errors = _onp.where(is_better[:, None], new_errors, errors)
            damping = _onp.where(
                is_active, _onp.where(is_better, damping / 10, damping * 10), damping
            )
            is_rejected = is_active & ~is_better
            if _onp.any(is_rejected):
                jacobian = _onp.where(
                    is_rejected[:, None, None], get_jacobian(x, errors), jacobian
                )

        # One Newton step from where the loop stopped. The loop stops on the size of the errors, which can leave an
        # unknown 1e-4 degrees from the trim where a control is weak (dCm/dflap of -0.004 per degree); the step leaves
        # about the square of that. It costs no run of the analysis, which runs at the end anyway to set the state.
        is_done = get_size(errors) <= tolerance
        transposed = jacobian.transpose(0, 2, 1)
        newton = -_onp.linalg.solve(
            transposed @ jacobian + 1e-20 * _onp.eye(len(unknowns)),
            transposed @ errors[:, :, None],
        )[:, :, 0]
        new_x = _onp.where(
            is_done[:, None],
            _onp.clip(
                x + newton, list(lower_bound.values()), list(upper_bound.values())
            ),
            x,
        )
        new_errors = get_errors(new_x)  # Also sets the state
        is_better = get_size(new_errors) <= get_size(errors)
        x = _onp.where(is_better[:, None], new_x, x)
        if _onp.all(is_better):
            errors = new_errors
        else:  # Where the step made the errors larger, which a Jacobian of differences (AVL) may: back, and set the state
            errors = get_errors(x)

        ##### Check the solution
        is_trimmed = get_size(errors) <= tolerance
        if not _onp.all(is_trimmed):
            failed = _onp.flatnonzero(~is_trimmed)
            velocities = _onp.broadcast_to(op_point.velocity, shape).reshape(n)[failed]
            indices = failed
            if len(shape) > 1:  # One row of indices for each
                indices = _onp.argwhere(~is_trimmed.reshape(shape))
            i = failed[0]
            first_errors, first_x = errors[i], x[i]
            state = ", ".join(f"{k} = {v:.1f} deg" for k, v in zip(unknowns, first_x))
            names = ["lift", "pitching moment", "rolling moment", "yawing moment"]
            names = [*names, "side force"][: len(unknowns) - (thrust is not None)]
            remaining = ", ".join(f"{k}: {v:.2g}" for k, v in zip(names, first_errors))
            if thrust is not None:
                remaining += f", and of the thrust, in degrees of flight path angle, {first_errors[-1]:.2g}"

            # The thrust error is in degrees: by more than one weight, no flight path angle balances it
            if thrust is not None and abs(first_errors[-1]) > 180 / _onp.pi:
                cause = "The thrust differs from the drag by more than the weight: no flight path angle balances it."
            elif (
                first_errors[0] < -1e-3
                and jacobian[i, 0, 0] < 0.5 * initial_lift_slope[i]
            ):
                cause = "The lift is too low: the airplane flies too slowly for its weight (stall)."
            elif len(self.controls) == 3 and _onp.all(_onp.abs(first_errors) < 1e-3):
                cause = (
                    "The side force hardly depends on the sideslip angle, so it cannot be removed. "
                    "With two `controls` instead of three, it is allowed to remain."
                )
            else:
                cause = (
                    "Deflections of up to 30 degrees cannot balance the airplane: a control surface "
                    "is too small, or the center of gravity is too far from the neutral point."
                )

            def show(values):
                return _onp.array2string(
                    values, separator=", ", threshold=20, precision=4
                )

            message = (
                f"Found no trim for {len(failed)} of {n} operating point(s): those at the index(es) "
                f"{show(indices)}, at velocity = {show(velocities)} m/s."
                + (
                    " This error's `trim` holds the trims of the others, with NaN for these."
                    if _onp.any(is_trimmed)
                    else ""
                )
                + f"\nAt the first one: {cause}\n"
                f"The closest state is {state}. There, the errors, as coefficients, are "
                f"{remaining}."
                + "".join(f"\n{finding}" for finding in [compare() for compare in used.values()] if finding)
            )
            self._set_nan_where(~is_trimmed)
            error = Trim.TrimError(message)
            error.trim = self
            raise error
        self._check_what_is_left_over()
        self._check_throw()

    class TrimError(RuntimeError):
        """
        There is no trim at some operating points. `trim` holds the others, with NaN for these. (Not in the lists
        `trim.aero["wing_aero_components"]` and `["fuselage_aero_components"]`, which are those of the last iteration.)
        """

        trim: "Trim"

    def _set_nan_where(self, is_failed: _onp.ndarray) -> None:
        """
        Replace the state at the operating points where `is_failed` (of numbers, one for each point of the flat batch)
        by NaN, without running the analysis.
        """
        shape = self._get_batch_shape(self.op_point)

        def mask(value):
            if not isinstance(value, (int, float, _onp.ndarray, _onp.number)):
                return value
            array = _onp.asarray(value)
            if array.dtype.kind not in "iuf" or (len(is_failed) > 1 and array.ndim == 0):
                return value  # The same for all points, such as a given angle
            if len(is_failed) == 1:  # Integers too, as objects keep them: NaN as floats
                return _onp.full(array.shape, _onp.nan)
            rows = is_failed.reshape(shape + (1,) * (array.ndim - len(shape)))
            return _onp.where(rows, _onp.nan, array.astype(float))

        self.deflections_deg = {k: mask(v) for k, v in self.deflections_deg.items()}
        self.airplane = self.airplane.with_control_deflections(
            deflections_deg=self.deflections_deg
        )
        self.op_point = self.op_point.get_new_instance_with_state(
            {
                k: mask(v) if k in ("alpha_deg", "beta_deg", "p", "q", "r") else v
                for k, v in self.op_point.state.items()
            }
        )
        if self._required_thrust is not None:
            self.flight_path_angle_deg = mask(self.flight_path_angle_deg)
        if "bank_angle_deg" in self._unknowns:
            self.bank_angle_deg = mask(self.bank_angle_deg)
        self.thrust = mask(self.thrust)
        self._note_on_op_point()
        self.aero = {k: mask(v) for k, v in self.aero.items()}

    def _get_errors_at(self, airplane: Airplane, op_point: OperatingPoint, x) -> Array:
        """
        Set the state for values `x` of the unknowns, and get the errors. Both have one row for each operating point of
        the flat batch.
        """
        shape = self._get_batch_shape(op_point, airplane)
        solution = {
            name: x[0, i] if shape == () else np.reshape(x[:, i], shape)
            for i, name in enumerate(self._unknowns)
        }
        self._set_state(airplane, op_point, solution)
        errors = self._get_errors()
        return np.stack(
            [np.reshape(np.broadcast_to(e, shape), len(x)) for e in errors], axis=1
        )

    def _get_batch_shape(self, op_point: OperatingPoint, airplane: Airplane | None = None) -> tuple[int, ...]:
        """
        Return the shape of the batch of operating points: those of `op_point`, of the mass properties, of the bank
        angle, the flight path angle, the thrust, and the shares of `propulsors` that are given, and of the deflections
        of the airplane's (`self.airplane` by default) other control surfaces, such as a flap, broadcast together.
        """
        airplane = self.airplane if airplane is None else airplane
        surfaces = [s for s in airplane._control_surfaces() if s.name not in self.controls]
        given = {"`bank_angle_deg`": self.bank_angle_deg, "`flight_path_angle_deg`": self.flight_path_angle_deg}
        return _broadcast_batches(
            type(self).__name__,
            [
                ("the operating point", op_point._batch_shape()),
                ("the mass properties", self.mass_props._batch_shape()),
                *((f"the deflection of {s.name!r}", np.shape(s.deflection_deg)) for s in surfaces),
                *((name, np.shape(x)) for name, x in given.items() if x is not None),
                *([] if self._required_thrust is None else [("`thrust`", np.shape(self._required_thrust))]),
                *((f"the share of {name!r}", np.shape(x)) for name, x in (self.propulsors or {}).items()),
            ],
        )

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
        self.flight_path_angle_deg = solution.get(
            "flight_path_angle_deg", self.flight_path_angle_deg
        )
        self.bank_angle_deg = solution.get("bank_angle_deg", self.bank_angle_deg)

        # In a steady turn, the airplane rotates about the vertical, which is in wind axes:
        turn_rate = self.g * np.tand(self.bank_angle_deg) / op_point.velocity  # [rad/s]
        if not self.turning:  # Straight
            turn_rate = 0 * turn_rate
        self.op_point.p, self.op_point.q, self.op_point.r = self.op_point.convert_axes(
            *[turn_rate * component for component in self._get_down()],
            from_axes="wind",
            to_axes="body",
        )

        self.aero = self._run_analysis(lambda analysis: analysis.run())
        self.thrust = self.aero["D"] + self.mass_props.mass * self.g * np.sind(
            self.flight_path_angle_deg
        )
        if self.propulsors is not None:  # Its part along the flight path balances these
            self.thrust = self.thrust / self._get_thrust_line()[0][0]
        self._note_on_op_point()

    def _note_on_op_point(self) -> None:
        """
        Note the flight path angle on the operating point, so that `get_modes()` can warn of a climb, and the moment of the
        thrust of `propulsors` about the center of gravity, which `asb.review()` can't see (see
        `OperatingPoint._set_flight_path_angle_deg()`).
        """
        moment = None if self.propulsors is None else [self.thrust * m for m in self._get_thrust_line()[1]]
        self.op_point._set_flight_path_angle_deg(self.flight_path_angle_deg, moment, self.airplane, self.mass_props)

    def _get_down(self) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
        """The direction of gravity, in wind axes: from the flight path angle and the bank angle."""
        return (
            -np.sind(self.flight_path_angle_deg),
            np.cosd(self.flight_path_angle_deg) * np.sind(self.bank_angle_deg),
            np.cosd(self.flight_path_angle_deg) * np.cosd(self.bank_angle_deg),
        )

    def _check_what_is_left_over(self) -> None:
        """
        Warn of what no equation of the trim balances, from 0.1% of the weight on: with fewer than three controls, the side
        force, and with fewer than two, the moments of the thrust of `propulsors` (those of the air are in `aero`). With
        numbers at once, in an `Opti` at its solution.
        """
        left = {}  # What is left over, as coefficients, by name
        if len(self.controls) < 3:
            left["side force"] = self._get_balance()[4]
        if self.propulsors is not None and len(self.controls) < 2:
            moments = self._get_thrust_line()[1]
            qS = self.op_point.dynamic_pressure() * self.airplane.s_ref
            lengths = [self.airplane.b_ref, self.airplane.c_ref, self.airplane.b_ref]
            for i in [0, 2] if self.controls else [0, 1, 2]:
                name = ["rolling", "pitching", "yawing"][i]
                left[f"{name} moment of the thrust"] = self.thrust * moments[i] / (qS * lengths[i])
        if left:
            per_weight = self.op_point.dynamic_pressure() * self.airplane.s_ref / (self.mass_props.mass * self.g)
            check_at_solution(functools.partial(_what_is_left_over, list(left)), *left.values(), per_weight)

    def _check_throw(self) -> None:
        """
        Warn where the hinge of a control of the trim is beyond the `deflection_limits_deg` of a surface on it, on either
        side: with numbers at once, in an `Opti` at its solution. It adds no bounds.
        """
        sides = _limited_sides(self.airplane, self.controls)
        if sides:
            values = [x for _, side in sides for x in side]
            check_at_solution(
                functools.partial(_needs_more_throw, [about for about, _ in sides], self.controls), *values,
                self.op_point.velocity,
            )

    @staticmethod
    def _check_propulsors(airplane: Airplane, propulsors: Any) -> None:
        """Raise an error unless `propulsors` gives shares of the thrust to propulsors of the airplane, one of each name."""
        if not isinstance(propulsors, Mapping):
            raise TypeError(
                "`propulsors` takes the share of the thrust of each propulsor, by name, as in `{\"Left\": 0.5, \"Right\": 0.5}`, "
                f"not a {type(propulsors).__name__}."
            )
        placed = airplane.propulsors
        names = {propulsor.name for propulsor in placed}
        for name in propulsors:
            if name not in names:
                raise ValueError(
                    f"The airplane has no propulsor named '{name}'. Its propulsors are: {sorted(map(str, names))}."
                )
            same = [p for p in placed if p.name == name]
            if len(same) > 2 or (len(same) == 2 and not _are_mirror_images(*same)):
                raise ValueError(
                    f"The airplane has {len(same)} propulsors named '{name}', so `propulsors` can't tell them apart: give "
                    "each its own name. (A symmetric propulsor and its mirror image share one name, and its share.)"
                )
        total = sum(propulsors.values())
        if not np.is_symbolic(total) and _onp.any(_onp.asarray(np.get_value(total)) == 0):
            raise ValueError(
                f"The shares of the thrust in `propulsors` add up to 0: {propulsors}. They are divided by their sum, so give "
                "at least one that is not 0, such as `{\"Left\": 1.0}` with the right engine out."
            )

    def _get_thrust_line(self) -> tuple[list, list]:
        """
        For a thrust of 1 N from `propulsors`: its force in wind axes [N], and its moment about the center of gravity in
        body axes [N m], each a list of x, y, z.
        """
        assert self.propulsors is not None
        placed = [p for p in self.airplane.propulsors if p.name in self.propulsors]
        total = sum(self.propulsors.values())
        force, moment = [0.0] * 3, [0.0] * 3
        for propulsor in placed:
            copies = sum(p.name == propulsor.name for p in placed)  # A symmetric one and its image share its share
            normal = np.array(propulsor.xyz_normal)
            share = self.propulsors[str(propulsor.name)] / (total * copies) / np.linalg.norm(normal)
            f = [share * normal[i] for i in range(3)]
            arm = [propulsor.xyz_c[i] - self.mass_props.xyz_cg[i] for i in range(3)]
            force = [force[i] + f[i] for i in range(3)]
            moment = [m + a for m, a in zip(moment, np.cross(arm, f, manual=True))]
        return (
            list(self.op_point.convert_axes(*force, from_axes="geometry", to_axes="wind")),
            list(self.op_point.convert_axes(*moment, from_axes="geometry", to_axes="body")),
        )

    def _get_errors(self) -> list[Vectorizable]:
        """
        Get the errors of the equations, as coefficients (e.g., of `CL`), which are zero in trim.
        """
        errors = self._get_balance()
        n_errors = {0: 1, 1: 2, 2: 4, 3: 5}[len(self.controls)]
        if self._required_thrust is None:
            return errors[:n_errors]
        # In degrees of the flight path angle, so that it is as exact as the other unknowns
        weight = self.mass_props.mass * self.g
        return errors[:n_errors] + [
            (self.thrust - self._required_thrust) / (weight * np.pi / 180)
        ]

    def _get_balance(self) -> list[Vectorizable]:
        """
        Get what is left over of lift, pitching, rolling and yawing moment, and side force, as coefficients, of which
        `controls` decides how many are equations of the trim.
        """
        weight = self.mass_props.mass * self.g
        lift = (
            weight * np.cosd(self.flight_path_angle_deg) / np.cosd(self.bank_angle_deg)
        )
        if not self.turning:  # Straight: the lift carries the weight's part across the wings, the side force the rest
            lift = weight * np.cosd(self.flight_path_angle_deg) * np.cosd(self.bank_angle_deg)

        ### Gyroscopic moments, in body axes. (The mass properties are in geometry axes.)
        p, q, r = self.op_point.p, self.op_point.q, self.op_point.r
        mass = self.mass_props
        H_x = mass.Ixx * p - mass.Ixy * q + mass.Ixz * r
        H_y = -mass.Ixy * p + mass.Iyy * q - mass.Iyz * r
        H_z = mass.Ixz * p - mass.Iyz * q + mass.Izz * r

        qS = self.op_point.dynamic_pressure() * self.airplane.s_ref
        b = self.airplane.b_ref
        c = self.airplane.c_ref

        L, Y, l_b, m_b, n_b = (self.aero[k] for k in ("L", "Y", "l_b", "m_b", "n_b"))
        if self.propulsors is not None:  # The thrust's parts across the flight path, and its moments
            (_, F_y, F_z), (M_x, M_y, M_z) = self._get_thrust_line()
            L, Y = L - self.thrust * F_z, Y + self.thrust * F_y
            l_b, m_b, n_b = l_b + self.thrust * M_x, m_b + self.thrust * M_y, n_b + self.thrust * M_z
        if not self.turning:  # With the part of the weight along the wings
            Y = Y + weight * np.cosd(self.flight_path_angle_deg) * np.sind(self.bank_angle_deg)
        errors = [
            (L - lift) / qS,
            (m_b - (r * H_x - p * H_z)) / (qS * c),
            (l_b - (q * H_z - r * H_y)) / (qS * b),
            (n_b - (p * H_y - q * H_x)) / (qS * b),
            Y / qS,
        ]
        return errors

    def _run_analysis(
        self,
        run: Callable[[Any], dict[str, Any]],
        op_point: OperatingPoint | None = None,
        airplane: Airplane | None = None,
    ) -> dict[str, Any]:
        """
        Run the aerodynamics analysis, at the trim or at `op_point`: once for the batch, if its `run()` takes one (as
        `_runs_on_batches()` lets it), else once for each operating point. With `airplane`, the batch is that of
        `op_point` and `airplane` alone, as in `get_static_margin()`.
        """
        op_point = self.op_point if op_point is None else op_point
        shape = self._get_batch_shape(op_point) if airplane is None else op_point._batch_shape()
        airplane = self.airplane if airplane is None else airplane
        analysis = _made_about_reference(self.analysis, airplane, op_point)  # About the center of gravity

        if self.opti_provided and isinstance(analysis, (AVL, NonlinearLiftingLine)):
            raise ValueError(
                f"{type(analysis).__name__} does not work within an optimization problem. "
                f"Use another `analysis`, or do not pass `opti`."
            )

        n = int(_onp.prod(shape))
        # Those of AeroSandbox but `AVL` and `NonlinearLiftingLine`, which solve one point at a time; subclasses of
        # `AeroBuildup`, whose own `run()` takes arrays
        takes_batches = getattr(type(analysis).run, "_batch_axes", lambda _: 0)(analysis) > 0
        is_vectorized = isinstance(analysis, AeroBuildup) or takes_batches
        if n == 1 or (is_vectorized and len(shape) == 1):
            return run(analysis)
        if is_vectorized:  # The batch, as the analyses take one (`_runs_on_batches()`)
            return _runs_on_batches()(run)(analysis)
        # The others, a user's too, are made for each point, as `analysis(airplane=..., op_point=...)`
        each = types.SimpleNamespace(airplane=airplane, op_point=op_point)
        return _runs_on_batches(one_at_a_time=True)(
            lambda point: run(_made_about_reference(self.analysis, point.airplane, point.op_point))
        )(each)

    @property
    def static_margin(self) -> float | np.ndarray:
        """
        The static margin in trim, as a fraction of `airplane.c_ref`, from the local derivatives. Positive is stable.

        This is `get_static_margin()`, which also gives it over a range of angles of attack.
        """
        return self.get_static_margin()

    def get_static_margin(
        self, *, alpha_step_deg: Vectorizable | None = None
    ) -> float | np.ndarray:
        """
        Return the static margin in trim, as a fraction of `airplane.c_ref`. Positive is stable.

        By default, this is the local one, -Cma / CLa, from the derivatives of the analysis: what `linearize()` and its
        modes see. With `alpha_step_deg`, half the range (+-), it is the secant -(Cm(alpha + step) - Cm(alpha - step)) /
        (CL(alpha + step) - CL(alpha - step)), with the control deflections, the angular rates and the center of gravity
        of the trim: both angles in one run of the analysis, without derivatives, so with any analysis, also
        `asb.AeroelasticAnalysis`, which has no local margin.

        Hold the secant in an optimization. Below a Reynolds number of about 300,000, the airfoils' lift curves bend
        where transition runs along the chord, and the local margin follows each bend: an optimizer finds where it dips.
        On a glider of the tests (3 m of span, 0.8 kg, NACA 2412 and 0010), trimmed at 12.75 m/s, the local margin is
        0.64 and the one over +-2 degrees 0.43 (the vortex lattice gives 0.39). Above about 3 million they agree to
        0.005. The guide "Trim and dynamic modes" shows both over speed. Where the lift `alpha_step_deg` above the trim
        is less than in trim, beyond the maximum lift, this warns: the range then includes the stall. It doesn't warn
        where the upper angle is past the maximum lift but still lifts more than the trim: there, the range includes the
        stall too, and the secant bends with it, unwarned. Check the maximum lift's angle where the trim is near it.

        Parameters
        ----------
        alpha_step_deg : Vectorizable | None
            Half the range of angles of attack, about the trim, over which to take the margin, such as 2. None (or 0):
            the local margin. [degrees]
        """
        if not _is_local(alpha_step_deg):  # Both angles in one run: the flat batch of the trim, below and then above it
            shape = self._get_batch_shape(self.op_point)
            n = int(_onp.prod(shape))

            def flat(x):
                return np.reshape(np.broadcast_to(x, shape), n)

            def twice(x):
                return np.concatenate([flat(x), flat(x)]) if np.ndim(x) > 0 else x

            alpha, step = flat(self.op_point.alpha_deg), flat(alpha_step_deg)
            op_point = self.op_point._map_inputs(twice)
            op_point.alpha_deg = np.concatenate([alpha - step, alpha + step])
            surfaces = self.airplane._control_surfaces()
            airplane = self.airplane._with_deflections(
                {i: twice(s.deflection_deg) for i, s in enumerate(surfaces) if np.ndim(s.deflection_deg) > 0}
            )
            airplane.xyz_ref = [twice(x) for x in self.airplane.xyz_ref]
            aero = self._run_analysis(lambda analysis: analysis.run(), op_point, airplane)
            CL, Cm = aero["CL"], aero["Cm"]
            check_at_solution(_beyond_maximum_lift, CL[n:], flat(self.aero["CL"]), flat(self.op_point.velocity), step)
            margin = -(Cm[n:] - Cm[:n]) / (CL[n:] - CL[:n])
            return margin[0] if shape == () else np.reshape(margin, shape)

        def run(analysis):
            if not hasattr(analysis, "run_with_stability_derivatives"):
                raise NotImplementedError(
                    f"{type(analysis).__name__} has no derivatives, so there is no local static margin. Take it over a "
                    f"range of angles of attack, as `get_static_margin(alpha_step_deg=2)` does, or use another "
                    f"analysis, such as `asb.LiftingLine`."
                )
            return analysis.run_with_stability_derivatives(
                alpha=True, beta=False, p=False, q=False, r=False
            )

        aero = self.aero if "Cma" in self.aero else self._run_analysis(run)
        return -aero["Cma"] / aero["CLa"]

    def linearize(self) -> "LinearizedFlight":
        """
        Linearize the flight about this trim: the derivatives of the equations of motion, in climbs, glides and turns.
        Experimental: its names, arguments and results may change in any 5.x release.

        `lin.A` is the Jacobian of `state_derivatives()` of an `asb.DynamicsRigidBody3DBodyEuler` at the trim, whose
        forces are those of the analysis at each state, with the thrust of the trim along its thrust line, gravity, and
        the added mass of the air (`asb.added_mass()`, at the trim's density, about the center of gravity). So it is the
        derivative of what `simulate()` flies with the same forces (see the example). The derivatives are exact, by
        automatic differentiation in the library of the trim: numbers, variables of an `Opti`, or tensors of PyTorch or
        JAX; so `lin.modes()` can be constrained in an optimization.

        Unlike the equations of `asb.get_modes()`, these hold where the flight path climbs or descends, in a turn, and
        with the thrust of `propulsors` off the center of gravity, and they count the added mass. In a climb,
        `get_modes()` can give the wrong sign of the spiral: for a glider that climbs at 25 degrees under power, a spiral
        that doubles in 2.6 s instead of one that is stable.

        **The thrust stays the same when the speed changes.** A propeller's thrust falls as the speed grows, and that
        damps the phugoid, which is mostly a change of speed: for a light airplane that climbs at 6 degrees, the phugoid
        grows with the thrust held (+0.004 1/s), and dies out at constant power (-0.017 1/s). For a thrust that changes
        with the speed, add to `lin.A` the column of the thrust in `lin.B` times dT/dV times the derivatives of the
        speed by the states, as in the example.

        What else it leaves out: without `propulsors`, the thrust acts along the trim's flight path, through the center
        of gravity, and turns with the airplane. The heading does not change, nor does the air's density with the
        height, which matters for a slow phugoid: for a transport at 11 km and Mach 0.78, 0.0073 Hz with a damping
        ratio of 0.06, where a flight in time through the atmosphere gives 0.0089 Hz and about 0.02.

        **The forces don't lag behind the state.** The analysis takes each state as a steady flow: with the rates, but
        not the rates of change of the angles. So two things are left out that move the modes: the lift of each wing
        builds up over a few chords of travel after a change (Wagner's function), and the tail meets the wing's downwash
        late, by the time that the air takes from the wing to the tail. The second is the Cm_alpha_dot of textbooks,
        -2 a_t V_H (l_t / c) d(epsilon)/d(alpha): about -3.4 for a light airplane of 635 kg, and -4 to -7 for model
        airplanes of 0.9 to 3 m. `asb.get_linearized_dynamics()` and `asb.get_modes()` take it as "Cmadot" (and
        "CLadot"); this doesn't. With both, in linear models of four powered airplanes (that light airplane, a motor
        glider of 3 m, and trainers of 1.5 and 0.9 m), the short period moved by 22 to 69%, more damped (mostly by the
        late downwash: 15 to 52% with it alone), the roll mode became 11 to 27% faster, and the Dutch roll 2 to 6% more
        damped. So for these, the modes here err on the safe side. The phugoid does not: its damping fell by 0.001 to
        0.007 1/s, so that the light airplane's at 27 m/s with the thrust held (-0.003 1/s) grows slightly
        (+0.0015 1/s). At constant power, no mode changed its sign. On a very light glider, the downwash takes longer
        to reach the tail than its fastest modes take to die out: on one of 67 g, about 0.2 s, against 0.04 to 0.08 s
        for its roll and short period. There, no correction of these modes by a number such as Cm_alpha_dot holds, and
        how far the two move them is not known.

        Returns
        -------
        LinearizedFlight
            Its `A` (..., 8, 8) and `B` (..., 8, len(controls) + 1), with the axes of the trim's batch first; its
            `states`, the velocity and the angular velocity in body axes and the bank and pitch angles; and its
            `inputs`, the `controls` [deg] and the thrust [N]. `lin.modes()` gives the modes of `get_modes()`.

        Examples
        --------
        >>> trim = asb.Trim(airplane, asb.OperatingPoint(velocity=15), mass_props, ["Elevator"], flight_path_angle_deg=6)
        >>> lin = trim.linearize()
        >>> lin.modes()["spiral"]["eigenvalue_real"]  # Positive if it diverges

        What `simulate()` flies, whose derivatives these are (without `propulsors`, so with the thrust along the trim's
        flight path), from the trim with a gust of 0.5 m/s from below:

        >>> thrust_line = np.array(trim.op_point.convert_axes(1, 0, 0, from_axes="wind", to_axes="body"))
        >>> def add_forces(dyn):
        >>>     aero = asb.AeroBuildup(trim.airplane, dyn.op_point, xyz_ref=mass_props.xyz_cg).run()
        >>>     dyn.add_force(force=aero["F_b"], axes="body")
        >>>     dyn.add_moment(moment=aero["M_b"], axes="body")
        >>>     dyn.add_force(*(trim.thrust * thrust_line), axes="body")
        >>>     dyn.add_gravity_force()
        >>> added = asb.added_mass(trim.airplane, density=trim.op_point.atmosphere.density(), xyz_ref=mass_props.xyz_cg)
        >>> u, v, w = trim.op_point.convert_axes(trim.op_point.velocity, 0, 0, from_axes="wind", to_axes="body")
        >>> pitch = np.radians(trim.op_point.alpha_deg + trim.flight_path_angle_deg)
        >>> dyn = asb.DynamicsRigidBody3DBodyEuler(mass_props, u_b=u, v_b=v, w_b=w + 0.5, theta=pitch, added_mass=added)
        >>> flown = dyn.simulate(np.linspace(0, 2, 11), add_forces)

        A thrust that falls with the speed, as a propeller's at constant power, T = P / V: the speed changes with u, v and
        w along the flight path. (This works for a batch of trims, too.)

        >>> direction = trim.op_point.convert_axes(1, 0, 0, from_axes="wind", to_axes="body")  # dV/d(u, v, w)
        >>> thrust_by_speed = -trim.thrust / trim.op_point.velocity  # dT/dV at constant power [N s/m]
        >>> changes = [thrust_by_speed * d for d in direction]  # dT/d(u, v, w)
        >>> thrust_by_state = np.stack(np.broadcast_arrays(*changes, 0, 0, 0, 0, 0), axis=-1)  # dT/dx, of all 8 states
        >>> powered = asb.LinearizedFlight(trim, lin.A + lin.B[..., -1:] * thrust_by_state[..., None, :], lin.B)
        >>> powered.modes()["phugoid"]["eigenvalue_real"]
        """
        from aerosandbox.dynamics.flight_dynamics.linearized_flight import LinearizedFlight

        example = self.analysis(airplane=self.airplane, op_point=self.op_point)
        if not getattr(example, "_has_exact_derivatives", lambda: not isinstance(example, AVL))():
            raise NotImplementedError(
                f"`linearize()` differentiates the analysis exactly, and {type(example).__name__} gives no exact "
                "derivatives. Use another `analysis`, such as `asb.AeroBuildup`, or, for level flight, `asb.get_modes()` "
                "with the analysis's own stability derivatives."
            )

        def run(changes, flow):  # The air with the deflections of `controls` changed
            perturbed = copy.copy(self)
            perturbed.deflections_deg = {
                name: self.deflections_deg[name] + changes[i] for i, name in enumerate(self.controls)
            }
            perturbed.airplane = self.airplane.with_control_deflections(deflections_deg=perturbed.deflections_deg)
            perturbed.airplane.xyz_ref = list(self.mass_props.xyz_cg)
            return perturbed._run_analysis(lambda analysis: analysis.run(), flow)

        thrust_line = None
        if self.propulsors is not None:
            force, moment = self._get_thrust_line()
            thrust_line = (list(self.op_point.convert_axes(*force, from_axes="wind", to_axes="body")), moment)
        try:
            A, B = _linearize(
                self.airplane, self.op_point, self.mass_props, run, down=self._get_down(),
                shape=self._get_batch_shape(self.op_point), n=len(self.controls), thrust=self.thrust,
                thrust_line=thrust_line, g=self.g, like=_find_in(self, lambda x: x if np.library_of(x) else None),
            )  # fmt: skip
        except NoValueYet as error:
            raise NotImplementedError(
                f"`linearize()` differentiates the analysis exactly, and {type(example).__name__}.run() needs numbers "
                f"({error}). Write it with `aerosandbox.numpy`, or use another `analysis`."
            ) from error
        return LinearizedFlight(self, A, B)

    def _get_state(self) -> list:
        """The states of `LinearizedFlight` in trim: u, v, w, p, q, r, phi, theta (body axes)."""
        return _state_of(self.op_point, self._get_down())


def _state_of(op_point: OperatingPoint, down: Sequence[Vectorizable]) -> list:
    """
    The states of `LinearizedFlight` at an operating point whose vertical is `down` (in wind axes): u, v, w, p, q, r,
    phi, theta (body axes).
    """
    velocity = op_point.convert_axes(op_point.velocity, 0.0, 0.0, from_axes="wind", to_axes="body")
    down = op_point.convert_axes(*down, from_axes="wind", to_axes="body")
    return [*velocity, op_point.p, op_point.q, op_point.r, np.arctan2(down[1], down[2]), np.arcsin(-down[0])]


_LOADS = ("L", "D", "Y", "l_b", "m_b", "n_b")  # What `Trim` reads of the analysis
_RATES = ("u_b", "v_b", "w_b", "p", "q", "r", "phi", "theta")  # Of the states of `LinearizedFlight`


def _linearize(
    airplane: Airplane,
    op_point: OperatingPoint,
    mass_props: MassProperties,
    run: Callable[[list, OperatingPoint], dict[str, Any]],
    *,
    down: Sequence[Vectorizable],
    shape: tuple[int, ...],
    n: int = 0,
    thrust: Vectorizable = 0.0,
    thrust_line: tuple[list, list] | None = None,
    g: float = 9.81,
    like: Any = None,
) -> tuple[Array, Array]:
    """
    The dynamics of `Trim.linearize()`, and of `asb.review()` at a state that may not be in trim: A (..., 8, 8) and
    B (..., 8, n + 1), the Jacobians of `state_derivatives()` of an `asb.DynamicsRigidBody3DBodyEuler` by the states u,
    v, w, p, q, r, phi, theta (body axes) and by the inputs, n deflections [deg] and the thrust [N], at the state of
    `op_point` (its speed, angles and rates), whose vertical is `down` (wind axes), for a batch of `shape`.

    The forces: those of the air, `run(changes, flow)`, which runs the analysis about the center of gravity at the
    operating point `flow` with the n deflections changed by `changes`, and reads "L", "D", "Y", "l_b", "m_b" and "n_b";
    the `thrust`, along `thrust_line` (the force and the moment about the center of gravity of 1 N, body axes; None:
    along the velocity of the state, through the center of gravity), fixed in body axes; gravity; and the added mass of
    the air (`asb.added_mass()` of `airplane`). A force or moment fixed in body axes adds nothing to A: so where these
    do not balance, A is that of the state with what is missing held fixed in body axes, as the thrust is.

    The derivatives are exact, by `jacobian_of()` in the library of `like`: the loads by what they depend on in one run of
    the analysis, then the rates through them (chain rule). Raises `NoValueYet` where the analysis needs numbers.
    """
    from aerosandbox.dynamics.flight_dynamics.added_mass import added_mass
    from aerosandbox.dynamics.rigid_body import DynamicsRigidBody3DBodyEuler

    state = _state_of(op_point, down)
    masses = added_mass(airplane, density=op_point.atmosphere.density(), xyz_ref=mass_props.xyz_cg)

    def get_loads(changes):  # Of u, v, w, p, q, r, then of the deflections
        u, v, w, p, q, r = [x + changes[i] for i, x in enumerate(state[:6])]
        dyn = DynamicsRigidBody3DBodyEuler(u_b=u, v_b=v, w_b=w)  # For its angles of the flow, as `simulate()` has them
        flow = op_point.copy()
        flow.velocity, flow.alpha_deg, flow.beta_deg = dyn.speed, dyn.alpha_deg, dyn.beta_deg
        flow.p, flow.q, flow.r = p, q, r
        aero = run([changes[6 + i] for i in range(n)], flow)
        loads = np.stack([np.broadcast_to(aero[k], shape) for k in _LOADS], axis=-1)
        return loads, loads

    by_changes, loads = jacobian_of(get_loads, _onp.zeros(6 + n), like=like, has_aux=True)
    if thrust_line is None:
        thrust_line = ([x / op_point.velocity for x in state[:3]], [0.0, 0.0, 0.0])

    def get_rates(changes):  # Of the states, then of the inputs
        u, v, w, p, q, r, phi, theta = [x + changes[i] for i, x in enumerate(state)]
        dyn = DynamicsRigidBody3DBodyEuler(
            mass_props=mass_props, u_b=u, v_b=v, w_b=w, phi=phi, theta=theta, p=p, q=q, r=r, added_mass=masses
        )

        ### The air, at this state, from the derivatives of its loads
        air = loads + sum(by_changes[..., i] * changes[k] for i, k in enumerate([*range(6), *range(8, 8 + n)]))
        lift, drag, side_force, *moment = [air[..., i] for i in range(6)]
        flow = op_point.copy()
        flow.alpha_deg, flow.beta_deg = dyn.alpha_deg, dyn.beta_deg
        force = flow.convert_axes(-drag, side_force, -lift, from_axes="wind", to_axes="body")
        dyn.add_force(Fx=force[0], Fy=force[1], Fz=force[2], axes="body")
        dyn.add_moment(Mx=moment[0], My=moment[1], Mz=moment[2], axes="body")

        ### The thrust, along its line, which turns with the airplane
        push = thrust + changes[8 + n]
        force, moment = thrust_line
        dyn.add_force(Fx=push * force[0], Fy=push * force[1], Fz=push * force[2], axes="body")
        dyn.add_moment(Mx=push * moment[0], My=push * moment[1], Mz=push * moment[2], axes="body")
        dyn.add_gravity_force(g=g)

        rates = dyn.state_derivatives()
        return np.stack([np.broadcast_to(rates[k], shape) for k in _RATES], axis=-1)

    jacobian = jacobian_of(get_rates, _onp.zeros(8 + n + 1), like=like)
    return jacobian[..., :8], jacobian[..., 8:]


_THROW_DIGIT = 0.05  # [deg] Half the last digit of a deflection as the texts show it: less beyond a limit is at it

# A side of a hinge, for a surface on it with limits: (the surface's name, whether the side is the mirrored one of a
# symmetric wing, the index of its wing among the airplane's, the names of the other surfaces on the hinge, and the sign
# of the surface's deflection on that side)
_Side = tuple[str, bool, int, tuple[str, ...], int]


def _limited_sides(airplane: Airplane, names: Sequence[str] | None = None) -> list[tuple[_Side, tuple[Any, ...]]]:
    """
    Each side of each hinge that a control surface with `deflection_limits_deg` is on, for each such surface (with
    `names`, only on the hinges that one of them is on): its `_Side`, and its `deflection_deg`, the hinge's deflection
    on that side, and its least and its greatest deflection. The limits bound the hinge: the surfaces on one (of a
    cross-section, at one hinge point of one edge, such as a flap and an aileron, or the elevator and the rudder of a
    V-tail) add up on each side, as the analyses deflect them, and their sum lies within the limits of each. The wings
    are those placed in airplane axes (`airplane.wings`), so that one mirrored by its group has its mirrored side.
    """
    from aerosandbox.geometry.wing import _hinge_of

    if all(s.deflection_limits_deg is None for s in airplane._control_surfaces()):
        return []
    sides = []
    for w, wing in enumerate(airplane.wings):
        for xsec in wing.xsecs[:-1]:  # (A surface runs from its cross-section to the next)
            hinges: dict[tuple, list] = {}
            for surface in xsec.control_surfaces:
                hinges.setdefault(_hinge_of(surface), []).append(surface)
            for hinge in hinges.values():
                if names is not None and not any(s.name in names for s in hinge):
                    continue
                for mirrored in (False, True) if wing.symmetric and not all(s.symmetric for s in hinge) else (False,):
                    signs = [-1 if mirrored and not s.symmetric else 1 for s in hinge]
                    total = functools.reduce(lambda a, b: a + b, [k * s.deflection_deg for k, s in zip(signs, hinge)])
                    for k, s in zip(signs, hinge):
                        if s.deflection_limits_deg is not None:
                            others = tuple(dict.fromkeys(o.name for o in hinge if o is not s))
                            sides.append(((s.name, mirrored, w, others, k), (s.deflection_deg, total, *s.deflection_limits_deg)))
    return sides


def _throw_left(
    sides: Sequence[_Side], *values, per_wing: bool = False
) -> tuple[tuple[int, ...], dict[Any, dict[str, Any]]]:
    """
    How far each control surface can still move, by name (or with `per_wing`, by its name and the index of its wing),
    from the numbers of `_limited_sides()` (four for each side), all broadcast together. Returns the shape of their
    batch and, by name, at each point (flat): "left", the least over its sides and panels of how far its hinge is from
    the nearer of its limits [deg], negative beyond it; and of the side where that is least, "side" (its index in
    `sides`), "own" (the surface's `deflection_deg`), "deflection" (the hinge's, on that side), "limit" and "is_least".
    """
    arrays = [_onp.asarray(v, dtype=float) for v in values]
    shape = _onp.broadcast_shapes(*[a.shape for a in arrays])
    flat = [_onp.broadcast_to(a, shape).reshape(-1) for a in arrays]
    keys = [(side[0], side[2]) if per_wing else side[0] for side in sides]
    found: dict[Any, dict[str, Any]] = {}
    for key in dict.fromkeys(keys):
        rows = _onp.array([k for k, other in enumerate(keys) if other == key])
        own, d, least, greatest = (_onp.stack([flat[4 * k + i] for k in rows]) for i in range(4))
        left = _onp.fmin(d - least, greatest - d)  # (sides, points)
        worst = _onp.argmin(_onp.where(_onp.isnan(left), _onp.inf, left), axis=0)
        points = _onp.arange(left.shape[1])
        is_least = (d - least)[worst, points] <= (greatest - d)[worst, points]
        found[key] = {
            "left": left[worst, points],
            "side": rows[worst],
            "own": own[worst, points],
            "deflection": d[worst, points],
            "limit": _onp.where(is_least, least[worst, points], greatest[worst, points]),
            "is_least": is_least,
        }
    return shape, found


def _on_its_hinge(side: _Side, own: float, d: float, quote: bool = True) -> tuple[str, str]:
    """
    The deflection of a surface's hinge on a side, as the texts show it: its value, and after it, where that is not the
    surface's own `deflection_deg` `own`, on which side and with which other surfaces, such as " with 'Flap' on its hinge".
    """
    _, mirrored, _, others, sign = side
    where = " on its mirrored side" if mirrored else ""
    if f"{d:.1f}" != f"{sign * own:.1f}":
        where += " with " + " and ".join(repr(o) if quote else o for o in others) + " on its hinge"
    return f"{d:.1f} deg", where


def _by_hinges(
    sides: Sequence[_Side], throws: dict[Any, dict[str, Any]], first: Sequence[str] = (), per_wing: bool = False
) -> list[tuple[Any, list[Any], Any]]:
    """
    The surfaces of `_throw_left()` (by name, or with `per_wing`, by name and wing), in groups that share hinges (such
    as the elevator and the rudder of a V-tail), so that each hinge is told once: for each group, at each point, the
    least throw left of its surfaces, their keys, and the index of the one where it is least. Of surfaces as near their
    limits, the first: those named in `first` (a trim's controls), then in the order of `sides`.
    """

    def key(name: str, wing: int) -> Any:
        return (name, wing) if per_wing else name

    order = {key(name, w): (name not in first, k) for k, (name, _, w, _, _) in reversed(list(enumerate(sides)))}
    groups: dict[Any, list[Any]] = {}
    for name, _, w, others, _ in sides:
        members = [key(name, w), *[key(o, w) for o in others if key(o, w) in order]]
        joined = sorted({m for x in members for m in groups.get(x, [x])}, key=order.__getitem__)
        groups.update(dict.fromkeys(joined, joined))
    found = []
    for keys in sorted({id(g): g for g in groups.values()}.values(), key=lambda g: order[g[0]]):
        lefts = _onp.stack([_onp.where(_onp.isnan(throws[k]["left"]), _onp.inf, throws[k]["left"]) for k in keys])
        pick = _onp.argmin(lefts, axis=0)
        found.append((lefts[pick, _onp.arange(lefts.shape[1])], keys, pick))
    return found


def _past_maximum_lift(lift_above: Any, lift: Any) -> _onp.ndarray:
    """
    Where a static margin over +-step of angle of attack includes the stall: the lift `lift_above` at the step above the
    trim (or state) is less than `lift` there, as numbers. Used by `Trim.get_static_margin()` and `asb.review()`.
    """
    return _onp.asarray(lift_above, dtype=float) < _onp.asarray(lift, dtype=float)


def _beyond_maximum_lift(lift_above: Any, lift: Any, velocity: Any, step: Any) -> str | None:
    """
    The warning of `Trim.get_static_margin()` with `alpha_step_deg`, from the CL at the step above the trim, the CL in
    trim, the velocity and the step, each for the flat batch; None where the lift above the trim is more than in trim.
    """
    arrays = (_onp.asarray(x, dtype=float) for x in (lift_above, lift, velocity, step))
    lift_above, lift, velocity, step = _onp.broadcast_arrays(*arrays)
    beyond = _past_maximum_lift(lift_above, lift)
    if not beyond.any():
        return None
    w = int(_onp.argmax(beyond))
    count = int(beyond.sum())
    more = "" if count == 1 else f" (and at {count - 1} more of the {beyond.size} operating points)"
    return (
        f"At {velocity[w]:.3g} m/s{more}, the lift {step[w]:.3g} deg above the trim is less than in trim "
        f"(CL {lift_above[w]:.3f} against {lift[w]:.3f}): that angle lies beyond the maximum lift, so the static "
        f"margin over +-{step[w]:.3g} deg includes the stall. Give a smaller `alpha_step_deg`, or fly faster."
    )


def _needs_more_throw(sides: Sequence[_Side], controls: Sequence[str], *values) -> str | None:
    """
    The warning of `Trim._check_throw()`, from the numbers of `_limited_sides()` and then the velocity; None if each
    hinge of a control of the trim is within the `deflection_limits_deg` of each surface on it. One sentence for each
    hinge (and those that share a surface with it), of the surface with the least throw left.
    """
    arrays = [_onp.asarray(v, dtype=float) for v in values]
    shape = _onp.broadcast_shapes(*[a.shape for a in arrays])
    *values, velocity = [_onp.broadcast_to(a, shape) for a in arrays]
    _, throws = _throw_left(sides, *values)
    n = int(_onp.prod(shape))
    velocity = velocity.reshape(-1)
    by_index = len(_onp.unique(velocity)) < n  # Where the speed alone doesn't say which point
    found = []
    for left, names, pick in _by_hinges(sides, throws, controls):
        beyond = left < -_THROW_DIGIT
        if not beyond.any():
            continue
        w = int(_onp.argmin(_onp.where(beyond, left, _onp.inf)))
        name = names[pick[w]]
        throw = throws[name]
        side, own = sides[throw["side"][w]], throw["own"][w]
        d, where = _on_its_hinge(side, own, throw["deflection"][w])
        at = f"at {d}{where}" if d == f"{own:.1f} deg" else f"at {own:.1f} deg, so {d}{where}"
        index = _onp.unravel_index(w, shape)
        point = f"{velocity[w]:.3g} m/s"
        if by_index:
            point = f"the index {list(map(int, index)) if len(shape) > 1 else int(index[0])}, {point}"
        count = int(beyond.sum())
        place = "" if n == 1 else f", at {point} (1 of {n} operating points)"
        if count > 1:  # Where it is farthest, unless it is as far in each
            farthest = "" if _onp.ptp(left[beyond]) == 0 else f", the farthest at {point}"
            place = f", in {count} of {n} operating points{farthest}"
        found.append(
            f"Trim needs {name!r} {at}, beyond its {'least' if throw['is_least'][w] else 'greatest'} deflection of "
            f"{throw['limit'][w]:.1f} (`deflection_limits_deg`){place}: it can't trim there."
        )
    if not found:
        return None
    return " ".join(found) + " Fly at another speed, move the center of gravity, or give the surface more area or travel."


def _are_mirror_images(a, b) -> bool:
    """Whether two placed propulsors are mirror images of each other about the XZ plane; True if that is known only later."""
    places = [np.array(p.xyz_c) for p in (a, b)], [np.array(p.xyz_normal) for p in (a, b)]
    if np.is_symbolic(places):
        return True
    mirror = _onp.array([1.0, -1.0, 1.0])
    return all(_onp.allclose(_onp.asarray(np.get_value(x)), mirror * _onp.asarray(np.get_value(y))) for x, y in places)


def _what_is_left_over(names: list[str], *values) -> str | None:
    """The warning of `Trim._check_what_is_left_over()`, from the values of what is left over and qS / W; None if none."""
    *coefficients, per_weight = (_onp.asarray(v, float) for v in values)
    found = []
    for name, coefficient in zip(names, coefficients):
        largest = _onp.nanmax(_onp.abs(coefficient), initial=0)
        size = _onp.nanmax(_onp.abs(coefficient * per_weight), initial=0)  # (Of a moment: of the weight times the length)
        if size > 1e-3:  # (0.06 degrees of bank hold as much; the rounding of the analyses leaves 1e-5)
            if name == "side force":
                found.append(f"a side force of up to {size:.3g} of the weight (CY {largest:.3g})")
            else:
                found.append(f"a {name} about the center of gravity, as a coefficient up to {largest:.3g}")
    if not found:
        return None
    return (
        f"The trim leaves {' and '.join(found)} unbalanced: no equation holds it, since `controls` names too few "
        "controls, so this is no steady flight in that direction. (`trim.aero` holds the loads of the air alone.) "
        "Name more controls, such as an aileron and a rudder: three balance the side force, too."
    )


def _is_among(value: Any, kept: Any, tolerance: float) -> bool:
    """
    Whether an input of an operating point is still what a `Trim` found there (`kept`, see `OperatingPoint._of_trim()`):
    the same object, or numbers each among its numbers, as in a copy, a file, `sol()` or an index of its batch, to
    `tolerance` or to 1e-6 of their size (which float32 keeps).
    """
    if _is_same(value, kept):
        return True
    if np.is_symbolic(value) or np.is_symbolic(kept):
        return False
    values, found = (_onp.asarray(np.get_value(x), dtype=float) for x in (value, kept))
    close = _onp.isclose(_onp.reshape(values, (-1, 1)), _onp.reshape(found, (1, -1)), rtol=1e-6, atol=tolerance)
    return bool(_onp.all(_onp.any(close, axis=1)))


def _replaced_input(name: str, value: Any, controls: list[str]) -> str:
    """The error for an input of the operating point that a `Trim` finds itself, and that is given and not 0."""
    unit = " deg" if name == "beta_deg" else " rad/s"
    if np.is_symbolic(value):
        shown = "a variable of the optimization"
    else:
        values = _onp.asarray(np.get_value(value), dtype=float)
        shown = (f"{values.item():.4g}" if values.size == 1 else _onp.array2string(values, precision=4, threshold=6)) + unit
    if name == "beta_deg":
        return (
            f"The operating point has `beta_deg` = {shown}, but with {len(controls)} `controls` {controls} and a bank "
            "angle given, the trim finds the sideslip angle itself, so this one would be lost. To trim at this sideslip "
            "angle, as in a slip to land in a crosswind, give three `controls` (an elevator, an aileron and a rudder) "
            "with `bank_angle_deg=None, turning=False`: then the bank angle is found instead. Else give `beta_deg=0`."
        )
    return (
        f"The operating point has `{name}` = {shown}, but a trim sets the angular rates itself: those of a steady "
        f"turn at its `bank_angle_deg`, or none in straight flight, so this one would be lost. Give `{name}=0`, or the "
        "operating point of a trim, `trim.op_point`, which keeps those that it found."
    )
