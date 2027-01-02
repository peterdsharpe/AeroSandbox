import copy
from aerosandbox._callers import _user_stacklevel
import functools
import inspect
import warnings
from typing import TYPE_CHECKING, Any, Callable, Concatenate, ParamSpec, TypeVar

import numpy as _onp

import aerosandbox.numpy as np
from aerosandbox._renamed import renamed_arguments
from aerosandbox.common import (
    _library_in,
    _vector_components,
    _float_results,
    _Results,
    _runs_on_batches,
    _takes_deflections,
    _check_options,
    _find_in,
    _get_single_precision,
    _map_arrays,
    _map_tensors,
    _Batch,
)
from aerosandbox.numpy._unsolved import NoValueYet
from aerosandbox.numpy.typing import Array, Vectorizable
from aerosandbox.performance import OperatingPoint

if TYPE_CHECKING:
    from aerosandbox.geometry import Airplane


def _get_own_airfoil_method(error: Exception) -> str | None:
    """Return the name of an airfoil's own `get_aero_from_neuralfoil()`, if it raised this error since it needs numbers."""
    from aerosandbox.geometry.airfoil import Airfoil, KulfanAirfoil

    ours = {
        inspect.unwrap(cls.get_aero_from_neuralfoil).__code__  # Under its decorators
        for cls in (Airfoil, KulfanAirfoil)
    }
    traceback, method = error.__traceback__, None
    while traceback is not None:  # To the innermost one
        frame = traceback.tb_frame
        airfoil = frame.f_locals.get("self")
        if (
            frame.f_code.co_name == "get_aero_from_neuralfoil"
            and frame.f_code not in ours
            and isinstance(airfoil, Airfoil)
        ):
            method = f"{type(airfoil).__name__}.get_aero_from_neuralfoil()"
        traceback = traceback.tb_next
    return method


def _warn_of_differences(
    error: NoValueYet, what: str, black_box: str | None = None
) -> None:
    """
    Warn that `what` comes from finite differences, if `error` came from an airfoil's own method that needs numbers, from
    an `asb.black_box()` without derivatives of its own, or from `black_box`, the name of a user's code, if given. Else
    raise it. Derivatives are exact, by the rule of AeroSandbox, except for black boxes: such as an airfoil's own method
    that needs numbers, and may run another program.
    """
    box = error.black_box  # Set by `asb.black_box()`
    if box is not None:
        warnings.warn(
            f"{box} has no derivatives of its own, so finite differences give the {what}; give it `jacobian=` or "
            "`library=` for exact ones.",
            stacklevel=_user_stacklevel(),
        )
        return
    method = _get_own_airfoil_method(error) or black_box
    if method is None:
        raise error
    warnings.warn(
        f"{method} needs numbers, so finite differences give its {what}; write it with np.where() for exact ones.",
        stacklevel=_user_stacklevel(),
    )


def _refuse_batches_of_geometry(subject: str, surfaces: list, attributes: tuple[str, ...]) -> None:
    """
    Raise an error for control surfaces with arrays of geometry, such as hinge points, among `attributes`. (The wings
    check their sizes; arrays of deflections are a batch that `_runs_on_batches()` takes apart before, or passes on as a
    vector to an analysis that takes it.)
    """
    for name, part in [
        (attribute, surface)
        for surface in surfaces
        for attribute in attributes
    ]:
        shape = np.shape(getattr(part, name))
        if shape != ():
            raise ValueError(
                f"{subject} can't take a batch of airplanes, but here a {type(part).__name__} has a `{name}` of shape "
                f"{shape}. Geometry is one airplane: make a loop over the airplanes, or use `torch.vmap()` or "
                "`jax.vmap()`. (Operating points, reference points and deflections broadcast as a batch in every "
                "analysis; `AeroBuildup` also takes a vector of hinge points.)"
            )


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _prepares_airplane(
    method: Callable[Concatenate[Any, _P], _R],
) -> Callable[Concatenate[Any, _P], _R]:
    """
    Let a method of an analysis compute the reference values of its airplane only once, as they follow the geometry. Before,
    check the names of the airplane's options for this analysis.
    """

    @functools.wraps(method)
    def wrapped(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        airplane = self.airplane
        bodies = [*airplane.wings, *airplane.fuselages]
        xsecs = [xsec for body in bodies for xsec in body.xsecs]
        surfaces = [
            surface
            for wing in airplane.wings
            for xsec in wing.xsecs
            for surface in xsec.control_surfaces
        ]
        for part in (airplane, *bodies, *xsecs, *surfaces, *airplane.propulsors):
            _check_options(self, part)
        if not getattr(self, "_takes_batches_of_geometry", False):
            attributes = ("hinge_point",) if _takes_deflections(self) else ("deflection_deg", "hinge_point")
            _refuse_batches_of_geometry(type(self).__name__, surfaces, attributes)
        self.airplane = airplane._with_fixed_references()
        try:
            return method(self, *args, **kwargs)
        finally:
            self.airplane = airplane

    return wrapped


_COEFFICIENTS = ["CL", "CD", "CY", "Cl", "Cm", "Cn"]  # Whose derivatives the results give
# Of each angle: the key of its neutral point, the moment and the force whose derivatives place it, and their length
_NEUTRAL_POINTS = {"alpha_deg": ("x_np", "Cma", "CLa", "c_ref"), "beta_deg": ("x_np_lateral", "Cnb", "CYb", "b_ref")}


def _keys_of(name: str) -> list[str]:
    """The keys of the results that the derivatives by `name`, such as "alpha_deg", give, in their order."""
    keys = [coefficient + ("u" if name == "velocity" else name[0]) for coefficient in _COEFFICIENTS]
    return keys + ([_NEUTRAL_POINTS[name][0]] if name in _NEUTRAL_POINTS else [])


def _neutral_point(x_ref: Any, moment: Any, force: Any, length: Any) -> Any:
    """The x of a neutral point [m], from the derivatives of a moment and a force about `x_ref`."""
    force = np.where(force == 0, np.nan, force)  # Without any force, there is no neutral point.
    return x_ref - moment / force * length


def _is_local(step: Any) -> bool:
    """Whether a step of the angles, `alpha_step_deg` or `beta_step_deg`, asks for local derivatives: None, or zeros."""
    if step is None or np.is_symbolic(step):
        return step is None
    zero = _onp.asarray(np.get_value(step)) == 0
    if zero.any() and not zero.all():
        raise ValueError(f"Steps of 0 (local derivatives) and others (secants) can't be mixed in one call: {step!r}.")
    return bool(zero.all())


class _StabilityDerivatives:
    """
    Adds `run_with_stability_derivatives()` to an aerodynamics analysis.

    Analyses that can share work between similar operating points override `_run_at()`.
    """

    # What the analysis has
    airplane: "Airplane"
    op_point: OperatingPoint
    xyz_ref: Array  # The moment reference point, which follows the airplane's if not given
    run: Callable[..., dict[str, Any]]

    # Whether arrays in the airplane, such as the deflections of control surfaces, can stand for a batch of airplanes
    _takes_batches_of_geometry = False
    # Whether arrays of the deflections alone can, as a vector of the flat batch (see `_takes_deflections()`)
    _takes_batches_of_deflections = False

    _initial_vortex_strengths = (
        None  # Where an iterative solver starts. By default, it makes a guess.
    )

    @renamed_arguments  # Names the options in its error for a 4.x call that gives them by position
    def run_with_stability_derivatives(
        self,
        *,
        alpha: bool = True,
        beta: bool = True,
        p: bool = True,
        q: bool = True,
        r: bool = True,
        u: bool = False,
        alpha_step_deg: Vectorizable | None = None,
        beta_step_deg: Vectorizable | None = None,
    ) -> dict[str, Any]:
        """
        Compute the aerodynamic forces and moments on the airplane, and the stability derivatives.

        Arguments essentially determine which stability derivatives are computed. If a stability
        derivative is not needed, setting its argument to False will speed up the computation.

        The derivatives are local, by default: so are 'x_np' and the static margin that follows from it. With
        `alpha_step_deg` (or `beta_step_deg`), those by the angle of attack (or of sideslip) are secants over a range
        about the operating point, of the same keys: 'Cma' is (Cm(alpha + step) - Cm(alpha - step)) / (2 step), per
        radian. Below a Reynolds number of about 300,000, the airfoils' lift curves bend where transition runs along
        the chord, and a local 'x_np' follows each bend: a secant says how the airplane meets a gust of that size, and
        is the one to hold in an optimization (see `Trim.get_static_margin()`). The secants take one more run of the
        analysis, without derivatives: of twice the batch, or with both steps, of four times it.

        Parameters
        ----------
        alpha : bool
            If True, compute the stability derivatives with respect to the angle of attack
            (alpha).
        beta : bool
            If True, compute the stability derivatives with respect to the sideslip angle (beta).
        p : bool
            If True, compute the stability derivatives with respect to the body-axis roll rate
            (p).
        q : bool
            If True, compute the stability derivatives with respect to the body-axis pitch rate
            (q).
        r : bool
            If True, compute the stability derivatives with respect to the body-axis yaw rate
            (r).
        u : bool
            If True, compute the stability derivatives with respect to the speed, as u / V: at
            the same angles of attack and sideslip, the same atmosphere (so the Mach and Reynolds
            numbers change with the speed), and the same rates p, q and r [rad/s]. These are what
            `asb.get_modes()` needs for the phugoid: at low Reynolds numbers, or near Mach 1,
            the coefficients change with the speed. Off by default: in `VortexLatticeMethod`,
            whose influences change with the Mach number, it takes about 6 times as long.
        alpha_step_deg : Vectorizable | None
            Half the range (+-) of angles of attack over which the derivatives by it ('CLa', 'Cma', ..., and 'x_np')
            are secants, such as 2, or an array of them that broadcasts to the batch; None (or 0): local. Needs
            `alpha=True`. [degrees]
        beta_step_deg : Vectorizable | None
            The same for the sideslip angle ('CYb', 'Cnb', ..., and 'x_np_lateral'); needs `beta=True`. The rates and
            the speed have no step: their derivatives stay local. [degrees]

        Returns
        -------
        dict[str, Any]
            A dictionary with the same keys as the results of `run()`.

            Along with additional keys, depending on the value of the `alpha`, `beta`, `p`, `q`,
            and `r` arguments. For example, if `alpha=True`, then the following additional keys
            will be present:

            - 'CLa' : the lift coefficient derivative with respect to alpha [1/rad]
            - 'CDa' : the drag coefficient derivative with respect to alpha [1/rad]
            - 'CYa' : the sideforce coefficient derivative with respect to alpha [1/rad]
            - 'Cla' : the rolling moment coefficient derivative with respect to alpha [1/rad]
            - 'Cma' : the pitching moment coefficient derivative with respect to alpha [1/rad]
            - 'Cna' : the yawing moment coefficient derivative with respect to alpha [1/rad]
            - 'x_np' : the neutral point location in the x direction [m]

            With `beta=True`, there is also 'x_np_lateral', the same for sideslip and the yawing
            moment [m].

            Moments are about `xyz_ref`, the origin by default. Only if it is the center of gravity,
            a negative 'Cma' and a positive 'Cnb' mean that the airplane is stable in pitch and yaw.
            The neutral points hardly depend on it.

            The derivatives with respect to the rates are nondimensional: 'CLp' and 'CLr' are with
            respect to p * b_ref / (2 * velocity) and r * b_ref / (2 * velocity), and 'CLq' is with
            respect to q * c_ref / (2 * velocity).

            With `u=True`, 'CLu', 'CDu', 'CYu', 'Clu', 'Cmu' and 'Cnu' are the derivatives with
            respect to u / V, the u derivatives of Etkin and Reid, "Dynamics of Flight", 3rd ed.,
            1996, chapter 5: V times the derivative with respect to the speed. They leave out the change of the
            dynamic pressure, which the equations of motion add (the 2 * CD of X_u). The rates stay
            the same, as in the equations of motion, whose states they are: so where they are not
            zero, 'CLu' includes -q * c_ref / (2 * velocity) * 'CLq', and the like.

            With `alpha_step_deg` or `beta_step_deg`, the results say so: 'alpha_step_deg' or 'beta_step_deg' is the
            step of their secants, as given; without, neither key is there.

        Examples
        --------
        >>> analysis = asb.AeroBuildup(airplane, op_point, xyz_ref=mass_props.xyz_cg)
        >>> aero = analysis.run_with_stability_derivatives(alpha_step_deg=2)
        >>> static_margin = (aero["x_np"] - mass_props.x_cg) / airplane.c_ref  # Over +-2 degrees of angle of attack
        """
        steps = {}  # Of the angles whose derivatives are secants [deg]
        for name, is_needed, step in (("alpha", alpha, alpha_step_deg), ("beta", beta, beta_step_deg)):
            if step is not None and not is_needed:
                raise ValueError(
                    f"`{name}_step_deg={step!r}` asks for secants of the derivatives by {name}, but `{name}=False` "
                    f"leaves them out. Give `{name}=True`, or no `{name}_step_deg`."
                )
            if not _is_local(step):
                steps[f"{name}_deg"] = step
        results = self._run_with_local_derivatives(
            alpha=alpha and "alpha_deg" not in steps, beta=beta and "beta_deg" not in steps, p=p, q=q, r=r, u=u
        )
        if not steps:
            return results
        results.update(self._get_secants(steps))
        # In the order of the local ones: the derivatives by each of these, after the results of `run()`
        derived = [key for name in ("alpha_deg", "beta_deg", "p", "q", "r", "velocity") for key in _keys_of(name)]
        keys = [key for key in results.keys() if key not in derived] + [key for key in derived if key in results.keys()]
        return _Results({key: results[key] for key in keys} | {f"{k[:-4]}_step_deg": v for k, v in steps.items()})

    # One point at a time where `run()` runs so and can add equations to an optimization (`_get_equations()`): each
    # point's derivatives by the unknowns that its equations determine then come from its own run, which only has them.
    # Elsewhere the batch goes into `run()` as it comes, which copies less per point. (So does a `run()` of a subclass
    # without `_runs_on_batches()`.)
    @_runs_on_batches(
        one_at_a_time=lambda self: type(self)._get_equations is not _StabilityDerivatives._get_equations
        and getattr(type(self).run, "_batch_axes", lambda _: 1)(self) == 0
    )
    @_prepares_airplane
    def _run_with_local_derivatives(
        self, *, alpha: bool, beta: bool, p: bool, q: bool, r: bool, u: bool
    ) -> dict[str, Any]:
        """`run_with_stability_derivatives()` without steps: the local derivatives, of the batch in any shape."""
        is_exact = self._has_exact_derivatives()
        dtype = None if is_exact else _find_in(self, _get_single_precision)
        if dtype is not None:  # It has too few digits for the finite differences below
            analysis = _map_tensors(np.change_precision, self)
            if _find_in(analysis, _get_single_precision) is None:
                results = analysis._run_with_local_derivatives(
                    alpha=alpha, beta=beta, p=p, q=q, r=r, u=u
                )
                results, attributes = _map_tensors(
                    lambda x: np.change_precision(x, dtype), [results, vars(analysis)]
                )
                self.__dict__ = attributes | self.__dict__  # Those that `run()` sets
                return results

        is_needed = {"alpha_deg": alpha, "beta_deg": beta, "p": p, "q": q, "r": r, "velocity": u}
        airplane = self.airplane
        # One radian of each. For the rates, this is the change of angle that they cause at b_ref / 2 or
        # c_ref / 2 from the center of rotation. For the speed, a change of u / V by 1.
        radians = {
            "alpha_deg": np.degrees(1),
            "beta_deg": np.degrees(1),
            "p": 2 * self.op_point.velocity / airplane.b_ref,  # [rad/s]
            "q": 2 * self.op_point.velocity / airplane.c_ref,
            "r": 2 * self.op_point.velocity / airplane.b_ref,
            "velocity": self.op_point.velocity,  # [m/s]
        }
        radians = {name: radian for name, radian in radians.items() if is_needed[name]}
        coefficients = _COEFFICIENTS

        exact = None
        if is_exact and radians:
            try:
                exact = self._run_with_derivatives(coefficients, radians)
            except NoValueYet as error:
                _warn_of_differences(error, "stability derivatives")
        results, derivatives = (
            exact
            if exact is not None
            else self._get_differences(coefficients, radians, dtype)
        )

        for name in radians:
            for coefficient in coefficients:  # Such as "CLa", and "CLu" of the velocity
                results[coefficient + ("u" if name == "velocity" else name[0])] = derivatives[name][coefficient]

            if name in _NEUTRAL_POINTS:
                key, moment, force, length = _NEUTRAL_POINTS[name]
                x_ref = _vector_components(self.xyz_ref)[0]
                results[key] = _neutral_point(x_ref, results[moment], results[force], getattr(airplane, length))

        return _Results(_float_results(results))

    def _get_secants(self, steps: dict[str, Any]) -> dict[str, Any]:
        """
        The secants of the coefficients over +-`steps[name]` degrees of each angle, per radian, by the keys of the
        derivatives ("CLa", ...), and the neutral points that follow ("x_np", ...), in the shape of the batch: from one
        run of the analysis, without derivatives, on its flat batch once for each angle and side. A step may be an array
        that broadcasts to the batch.
        """
        from aerosandbox.numpy._dispatch import convert_like

        batch = _Batch(self)
        n, shape = batch.n, batch.shape
        flat = {}  # Each step, for the flat batch
        for name, step in steps.items():
            try:
                fits = _onp.broadcast_shapes(np.shape(step), shape) == shape
            except ValueError:
                fits = False
            if not fits:
                raise ValueError(
                    f"`{name[:-4]}_step_deg` of shape {np.shape(step)} doesn't broadcast to the batch of "
                    f"{type(self).__name__}, of shape {shape}: give one step, or one for each operating point."
                )
            flat[name] = np.reshape(np.broadcast_to(step, shape), n)
        sides = [(name, sign) for name in steps for sign in (-1, 1)]
        analysis = batch.part(_onp.tile(_onp.arange(n), len(sides)))
        for name in steps:
            value = getattr(analysis.op_point, name)
            change = np.concatenate([(sign if of == name else 0) * flat[name] for of, sign in sides])
            if np.library_of(value) and np.library_of(change) is None:
                change = convert_like(change, value)
            setattr(analysis.op_point, name, value + change)
        results = analysis.run()

        def at(key: str, side: tuple[str, int]):
            values = results[key] if np.ndim(results[key]) else np.ones(len(sides) * n) * results[key]
            k = sides.index(side)
            return values[k * n : (k + 1) * n]

        secants = {}
        for name in steps:
            for coefficient in _COEFFICIENTS:
                secants[coefficient + name[0]] = (at(coefficient, (name, 1)) - at(coefficient, (name, -1))) / (
                    2 * np.radians(flat[name])
                )
            key, moment, force, length = _NEUTRAL_POINTS[name]
            x_ref = batch._flat[1][:, 0]  # Of the flat batch's reference points
            secants[key] = _neutral_point(x_ref, secants[moment], secants[force], getattr(self.airplane, length))
        return {key: value[0] if shape == () else np.reshape(value, shape) for key, value in secants.items()}

    def _has_exact_derivatives(self) -> bool:
        """Whether `run()` gives exact derivatives, see `_run_with_derivatives()`. Otherwise, these are differences."""
        return True

    def _run_with_derivatives(
        self, coefficients: list[str], radians: dict
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """
        Run the analysis, and get the derivatives of its results by changes of the operating point, exact: by automatic
        differentiation in forward mode, in the library of the inputs. For numbers, a single run on numbers that carry their
        derivatives (see `aerosandbox.numpy._dual`) gives both. Variables of an `Opti` get CasADi's derivatives.

        Parameters
        ----------
        coefficients : list[str]
            The keys of the results to differentiate.
        radians : dict
            For each attribute of the operating point, the change of it that a change of 1 stands for.

        Returns
        -------
        tuple[dict[str, Any], dict[str, dict[str, Any]]]
            The results of `run()`, and for each attribute, the derivatives of the coefficients by it.
        """
        # The arrays that a field of `added_velocity` holds show only in its values
        field = getattr(self, "added_velocity", None)
        inputs = [self] if field is None else [self, field(np.zeros((1, 3)))]
        tensor = _find_in(inputs, lambda x: x if np.library_of(x) else None)
        # With `opti=`, the analysis adds variables of its own to the problem. With unknowns, tensors are parameters of it
        if _library_in(inputs) == "unsolved" or getattr(self, "opti_provided", False):
            return self._run_with_derivatives_in_optimization(coefficients, radians)
        if tensor is not None:
            return self._get_derivatives(coefficients, radians, tensor)

        from aerosandbox.numpy import _dual

        k = len(radians)
        analysis = copy.copy(self)
        analysis.op_point = copy.copy(self.op_point)
        for i, (name, radian) in enumerate(radians.items()):
            value = getattr(self.op_point, name)
            shape = np.broadcast_shapes(np.shape(value), np.shape(radian))
            tangent = np.zeros((k,) + shape)
            tangent[i] = radian
            setattr(
                analysis.op_point,
                name,
                _dual.make(np.broadcast_to(value, shape), tangent),
            )
        results = analysis.run()
        derivatives = {
            name: {
                coefficient: _dual.tangent_of(results[coefficient], k)[i]
                for coefficient in coefficients
            }
            for i, name in enumerate(radians)
        }
        # What `run()` sets, but as plain numbers. (Not the airplane: mapping it would copy all of its parts.)
        attributes = {
            k: v for k, v in vars(analysis).items() if k not in ("op_point", "airplane")
        }
        self.__dict__.update(_map_arrays(_dual.get_value, attributes, ("dual",)))
        return _map_arrays(_dual.get_value, results, ("dual",)), derivatives

    def _run_with_derivatives_in_optimization(
        self, coefficients: list[str], radians: dict
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """
        `_run_with_derivatives()` for variables of an `Opti`: one record of the analysis, at the operating point plus changes
        that stand for zeros, gives the results and their derivatives by the changes.
        """
        from aerosandbox.numpy import _unsolved

        def run(changes):
            analysis = copy.copy(self)
            analysis.op_point = copy.copy(self.op_point)
            for i, (name, radian) in enumerate(radians.items()):
                change = getattr(self.op_point, name) + changes[i] * radian
                setattr(analysis.op_point, name, change)
            results = analysis.run()
            y = np.stack([results[key] for key in coefficients])
            return y, (results, analysis, changes, y)

        # One array for each change, so that an optimizer differentiates only along those that a problem uses
        columns, (results, analysis, changes, y) = _unsolved.jacobian_columns(
            run, np.zeros(len(radians)), has_aux=True
        )
        equations = analysis._get_equations(results)
        if equations is not None:
            # Variables that the problem's equations determine (`residuals == 0`) change with the operating point, too:
            # by the implicit function theorem, by -(dR/dv)^-1 dR/dchanges. This is a formula, exact at each iterate.
            residuals, unknowns = equations
            [inputs] = [i for i in _unsolved.get_inputs(unknowns) if i.node.fn is None]
            changes_of_unknowns = -np.linalg.solve(
                _unsolved.jacobian_formula(residuals, inputs),
                _unsolved.jacobian_formula(residuals, changes),
            )
            by_unknowns = _unsolved.jacobian_formula(y, inputs) @ changes_of_unknowns
            columns = [c + np.reshape(by_unknowns[:, i], np.shape(c)) for i, c in enumerate(columns)]
        # What `run()` sets
        self.__dict__.update(
            {
                k: v
                for k, v in vars(analysis).items()
                if k not in ("op_point", "airplane")
            }
        )
        derivatives = {
            name: {key: columns[i][j] for j, key in enumerate(coefficients)}
            for i, name in enumerate(radians)
        }
        return results, derivatives

    def _get_equations(self, results: dict) -> tuple | None:
        """
        Return the residuals that `run()` added to the user's `Opti` as equations, and the variables that they determine, or
        None if there are none. See `_run_with_derivatives_in_optimization()`.
        """
        return None

    def _get_derivatives(
        self, coefficients: list[str], radians: dict, tensor
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """`_run_with_derivatives()` for inputs of a library, such as `tensor`: by forward mode through `run()`."""
        from aerosandbox.numpy._dispatch import convert_like, jacobian_of

        def get_coefficients(changes):
            analysis = copy.copy(self)
            analysis.op_point = copy.copy(self.op_point)
            for i, (name, radian) in enumerate(radians.items()):
                change = getattr(self.op_point, name) + changes[i] * radian
                setattr(analysis.op_point, name, change)
            results = analysis.run()
            # What `run()` sets
            attributes = {
                k: v
                for k, v in vars(analysis).items()
                if k != "op_point" and (k not in vars(self) or v is not vars(self)[k])
            }
            y = np.stack([results[key] for key in coefficients])
            return y, (dict(results), attributes)

        if np.library_of(tensor) == "dual":
            raise NotImplementedError(
                "Stability derivatives have no derivatives by numbers yet. Make these inputs variables of an `Opti`, or "
                "tensors of PyTorch or JAX."
            )
        if np.library_of(tensor) in ("torch", "jax"):  # In their precision
            radians = {k: convert_like(v, tensor) for k, v in radians.items()}
        k = len(radians)
        takes_vectors = getattr(type(self).run, "_batch_axes", lambda _: 0)(self) == 1
        batch = _Batch(self).shape  # Of all that broadcasts with the operating point, as for `run()`
        # The batch of k points goes in front of it. Arrays of the batch elsewhere can't broadcast with that: of a field
        # (`added_velocity` may return them), and of hinge points (`AeroBuildup` takes a batch of airplanes by them)
        broadcasts = (not batch or getattr(self, "added_velocity", None) is None) and all(
            np.ndim(surface.hinge_point) <= 1 for surface in self.airplane._control_surfaces()
        )
        if np.library_of(tensor) == "torch" and takes_vectors and broadcasts and k > 1:
            # PyTorch's forward mode takes one direction at a time: so one run on a batch of k points, of which each
            # changes along one attribute, gives all derivatives, and one run at the point the results
            def get_batch(change):
                analysis = copy.copy(self)
                analysis.op_point = copy.copy(self.op_point)
                for i, (name, radian) in enumerate(radians.items()):
                    along = np.reshape(np.eye(k)[i], (k,) + (1,) * len(batch))
                    setattr(analysis.op_point, name, getattr(self.op_point, name) + change * radian * along)
                results = analysis.run()
                return np.stack([results[key] for key in coefficients])

            # No changes, in the tensor's precision: those of NumPy would make a speed of 40, and so all results, float64
            y, (results, attributes) = get_coefficients(convert_like(np.zeros(k), tensor))
            jacobian = np.moveaxis(jacobian_of(get_batch, np.zeros(()), like=tensor), 1, -1)
            self.__dict__.update(attributes)
            return results, {
                name: {key: jacobian[j, ..., i] for j, key in enumerate(coefficients)}
                for i, name in enumerate(radians)
            }
        jacobian, (results, attributes) = jacobian_of(
            get_coefficients, np.zeros(len(radians)), like=tensor, has_aux=True
        )
        self.__dict__.update(attributes)
        return results, {
            name: {key: jacobian[j, ..., i] for j, key in enumerate(coefficients)}
            for i, name in enumerate(radians)
        }

    def _get_differences(
        self, coefficients: list[str], radians: dict, dtype
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """The results of `run()`, and the derivatives of `_run_with_derivatives()`, but by differences, for black boxes."""
        # Of the finite differences. JAX has only single precision by default.
        step = np.radians(0.001 if dtype is None else 0.03)
        incremented_op_points: dict[tuple[str, int], OperatingPoint] = {}
        for name, radian in radians.items():
            for sign in (1, -1):
                op_point = copy.copy(self.op_point)
                # Don't use `+=`: the copy is shallow, so this would change the user's arrays.
                setattr(op_point, name, getattr(op_point, name) + sign * step * radian)
                incremented_op_points[name, sign] = op_point

        results, incremented_results = self._run_at(incremented_op_points)
        return results, {
            name: {
                key: (
                    incremented_results[name, 1][key]
                    - incremented_results[name, -1][key]
                )
                / (2 * step)
                for key in coefficients
            }
            for name in radians
        }

    def _run_at(
        self, incremented_op_points: dict[tuple[str, int], OperatingPoint]
    ) -> tuple[dict[str, Any], dict[tuple[str, int], dict[str, Any]]]:
        """
        Run the analysis at its operating point, and at others that are close to it.

        Parameters
        ----------
        incremented_op_points : dict[tuple[str, int], OperatingPoint]
            The other operating points. Each key is the name of the only attribute that differs, and the sign of its
            change.

        Returns
        -------
        tuple[dict[str, Any], dict[tuple[str, int], dict[str, Any]]]
            The results of `run()`, and at least the coefficients at each of the other points.
        """
        results = self.run()
        incremented_results = {}
        for name, op_point in incremented_op_points.items():
            analysis = copy.copy(self)
            analysis.op_point = op_point
            # Past stall, there can be several solutions. So start from the one that was found.
            # (The `run()` of a subclass may not have any.)
            analysis._initial_vortex_strengths = getattr(self, "vortex_strengths", None)
            incremented_results[name] = analysis.run()
        return results, incremented_results
