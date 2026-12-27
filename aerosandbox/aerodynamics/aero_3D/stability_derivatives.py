import warnings
from typing import Any

import casadi as cas
import numpy as _onp

import aerosandbox.numpy as np
from aerosandbox.numpy import _dual
from aerosandbox import _version5
from aerosandbox.common import _float_results


class _StabilityDerivatives:
    """
    Adds `run_with_stability_derivatives()` to an aerodynamics analysis.

    Analyses with their own solver override `_get_derivatives()`.
    """

    _initial_vortex_strengths = (
        None  # Where an iterative solver starts. By default, it makes a guess.
    )

    # Whether the run at changes that stand for zeros, for symbolic derivatives, gives the results of `run()`. Not for an
    # iterative solver, which starts there from the solution of `run()`.
    _results_at_changes = True

    def run_with_stability_derivatives(
        self,
        alpha: bool = True,
        beta: bool = True,
        p: bool = True,
        q: bool = True,
        r: bool = True,
    ) -> dict[str, Any]:
        """
        Compute the aerodynamic forces and moments on the airplane, and the stability derivatives.

        Arguments essentially determine which stability derivatives are computed. If a stability
        derivative is not needed, setting its argument to False will speed up the computation.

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
        """
        airplane = self.airplane
        radians = self._get_radians(alpha, beta, p, q, r)
        coefficients = ["CL", "CD", "CY", "Cl", "Cm", "Cn"]

        analysis = self._sharing_geometry()
        results = None
        if radians and analysis._dual_run_gives_results():
            try:
                derivatives, results = analysis._get_dual_derivatives(
                    coefficients, radians, with_results=True
                )
            except Exception:  # Such as `_dual.NoValue`; then as below
                pass
        if results is None:
            results = analysis.run()
            derivatives = {}
        if radians and not derivatives:
            try:
                derivatives = None
                if not np._is_symbolic([results[key] for key in coefficients]):
                    derivatives = analysis._get_dual_derivatives(coefficients, radians)
            except (
                Exception
            ):  # Such as `_dual.NoValue`, for code that needs plain numbers
                pass
            try:
                if derivatives is None:
                    derivatives, symbolic_results = analysis._get_derivatives(
                        coefficients, radians
                    )
                    if symbolic_results is not None:
                        # The same values, from the same graph as the derivatives, which share its nodes. The rest,
                        # such as the components' results, which still hold the changes, come from `run()`.
                        results.update(symbolic_results)
            except Exception as error:
                method = _get_own_airfoil_method(error)
                if method is None:
                    raise
                warnings.warn(
                    f"{method} needs numbers, so finite differences give the stability derivatives; write it "
                    "with np.where() for exact ones.",
                    stacklevel=2,
                )
                derivatives = analysis._get_differences(coefficients, radians)

        for name in radians:
            for coefficient in coefficients:  # Such as "CLa"
                results[coefficient + name[0]] = np.reshape(
                    derivatives[name][coefficient], np.shape(results[coefficient])
                )

            if name in ("alpha_deg", "beta_deg"):
                key, moment, force, length = {
                    "alpha_deg": ("x_np", "Cma", "CLa", airplane.c_ref),
                    "beta_deg": ("x_np_lateral", "Cnb", "CYb", airplane.b_ref),
                }[name]
                # Without any force, there is no neutral point.
                force = np.where(results[force] == 0, np.nan, results[force])
                results[key] = self.xyz_ref[0] - results[moment] / force * length

        return _float_results(results)

    def _get_radians(self, alpha, beta, p, q, r) -> dict:
        """
        Return one radian of each attribute of the operating point that is needed. For the rates, this is the change of
        angle that they cause at b_ref / 2 or c_ref / 2 from the center of rotation.
        """
        is_needed = {"alpha_deg": alpha, "beta_deg": beta, "p": p, "q": q, "r": r}
        airplane = self.airplane
        radians = {
            "alpha_deg": np.degrees(1),
            "beta_deg": np.degrees(1),
            "p": 2 * self.op_point.velocity / airplane.b_ref,  # [rad/s]
            "q": 2 * self.op_point.velocity / airplane.c_ref,
            "r": 2 * self.op_point.velocity / airplane.b_ref,
        }
        return {name: radian for name, radian in radians.items() if is_needed[name]}

    def _sharing_geometry(self) -> "_StabilityDerivatives":
        """
        Return the analysis that runs at the operating point, and whose copies run at changed ones. An analysis that can
        compute its geometry once for all of them returns a copy with it.
        """
        return self

    def _changed_by(self, radians: dict, changes) -> "_StabilityDerivatives":
        """Return a copy of the analysis, whose operating point is changed by `changes`, in units of `radians`."""
        analysis = self.copy()
        analysis.op_point = self.op_point.copy()
        for i, (name, radian) in enumerate(radians.items()):
            # Don't use `+=`: the copy is shallow, so this would change the user's arrays.
            setattr(
                analysis.op_point,
                name,
                getattr(self.op_point, name) + changes[i] * radian,
            )
        # Past stall, there can be several solutions. So start from the one that was found.
        # (The `run()` of a subclass may not have any.)
        analysis._initial_vortex_strengths = getattr(self, "vortex_strengths", None)
        return analysis

    def _get_dual_derivatives(
        self, coefficients: list[str], radians: dict, with_results: bool = False
    ):
        """
        The derivatives of `_get_derivatives()`, for numbers, by one run on numbers that carry their derivatives (see
        `aerosandbox.numpy._dual`), which is faster. This raises an error if the analysis needs plain numbers somewhere.

        With `with_results`, return also the results of this run, without their derivatives, and set the attributes
        that `run()` sets, in the same way: see `_dual_run_gives_results()`.
        """
        k = len(radians)
        changes = [_dual.make(0.0, direction) for direction in _onp.eye(k)]
        analysis = self._changed_by(radians, changes)
        before = dict(vars(analysis))
        results = analysis.run()
        derivatives = {
            name: {key: _dual.tangent_of(results[key], k)[i] for key in coefficients}
            for i, name in enumerate(radians)
        }
        if not with_results:
            return derivatives
        value = lambda x: x.value if type(x) is _dual.Dual else x
        for key, attribute in vars(analysis).items():
            if attribute is not before.get(key):  # Set by `run()`
                setattr(self, key, _dual.tree(value, attribute))
        return derivatives, _dual.tree(value, results)

    def _dual_run_gives_results(self) -> bool:
        """
        Whether the run on numbers with derivatives can also give the results, in place of `run()`: for numbers only,
        and where all that `run()` sets are arrays, also in lists, tuples and dictionaries. Its values are those of
        `run()`, except perhaps in the last digits (as those of the finite differences were, from one run at several
        operating points).
        """
        return False

    def _get_derivatives(
        self, coefficients: list[str], radians: dict
    ) -> dict[str, dict[str, Any]]:
        """
        Get the derivatives of the coefficients by changes of the operating point, exact: by CasADi's automatic
        differentiation, of a run at the operating point plus changes that stand for zeros.

        Parameters
        ----------
        coefficients : list[str]
            The keys of the results to differentiate.
        radians : dict
            For each attribute of the operating point, the change of it that a change of 1 stands for.

        Returns
        -------
        dict[str, dict[str, Any]]
            For each attribute, the derivatives of the coefficients by it: numbers if the inputs are numbers, or
            else CasADi expressions of the inputs, such as the variables of an `Opti`.
        """
        changes = cas.MX.sym("changes", len(radians))
        results = self._changed_by(radians, changes).run()
        return _differentiate(
            [results[key] for key in coefficients],
            coefficients,
            radians,
            changes,
            results if self._results_at_changes else None,
        )

    def _get_differences(
        self, coefficients: list[str], radians: dict
    ) -> dict[str, dict[str, Any]]:
        """The derivatives of `_get_derivatives()`, but by central differences, for black boxes."""
        step = np.radians(0.001)
        incremented_results = {}
        for name, radian in radians.items():
            for sign in (1, -1):
                analysis = self._changed_by({name: radian}, [sign * step])
                incremented_results[name, sign] = analysis.run()
        return {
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


def _differentiate(
    values: list,
    coefficients: list[str],
    radians: dict,
    changes: cas.MX,
    results: dict | None = None,
) -> tuple[dict[str, dict[str, Any]], dict | None]:
    """
    Differentiate `values`, which depend on `changes`, by these, at `changes = 0`: in forward mode, since CasADi's
    reverse mode with several directions loses derivatives (casadi#4542). This gives numbers if nothing else is
    symbolic, or else CasADi expressions.

    For CasADi expressions, also return those of `results` (of the run at `changes`), if given, that are expressions or
    lists of them, at `changes = 0`: these have the values of `run()`, from the same graph as the derivatives. Else, None.
    """
    columns = [
        cas.vec(value if isinstance(value, cas.MX) else cas.DM(value))
        for value in values
    ]
    # One forward sweep for each direction, not one along all: then a problem that uses the derivatives along some
    # directions only (such as Cnb alone) differentiates only their sweeps, in its Jacobian and Hessian.
    stacked = cas.vertcat(*columns)
    jacobian = cas.horzcat(*[cas.jtimes(stacked, changes, e) for e in _onp.eye(len(radians))])
    zeros = cas.DM.zeros(len(radians))
    if all(cas.is_equal(symbol, changes) for symbol in cas.symvar(jacobian)):
        jacobian = _onp.array(cas.Function("jacobian", [changes], [jacobian])(zeros))
        results = None
    else:
        # The expressions of the results, as such or in lists, substituted together with the derivatives, so that they
        # share the nodes of the graph. (`cas.substitute()` would make a copy of the graph, not shared with others.)
        places = []
        for key, value in (results or {}).items():
            if isinstance(value, cas.MX):
                places.append((key, None, value))
            elif isinstance(
                value, (list, tuple)
            ):  # Also vectors of results, see `_version5.items()`
                places += [
                    (key, i, x)
                    for i, x in enumerate(_version5.items(value))
                    if isinstance(x, cas.MX)
                ]
        jacobian, *substituted = cas.graph_substitute(
            [jacobian, *[x for _, _, x in places]], [changes], [zeros]
        )
        if results is not None:
            lists = {
                key: list(_version5.items(results[key]))
                for key, i, _ in places
                if i is not None
            }
            substituted_results = {}
            for (key, i, _), x in zip(places, substituted):
                if i is None:
                    substituted_results[key] = x
                else:
                    lists[key][i] = x
            for key, value in lists.items():
                substituted_results[key] = type(results[key])(value)
            results = substituted_results
    sizes = _onp.cumsum([0] + [column.numel() for column in columns])
    return {
        name: {
            key: jacobian[sizes[j] : sizes[j + 1], i]
            for j, key in enumerate(coefficients)
        }
        for i, name in enumerate(radians)
    }, results


def _get_own_airfoil_method(error: Exception) -> str | None:
    """Return the name of an airfoil's own `get_aero_from_neuralfoil()`, if it raised this error, since it needs numbers."""
    from aerosandbox.geometry.airfoil import Airfoil, KulfanAirfoil

    ours = {
        cls.get_aero_from_neuralfoil.__wrapped__.__code__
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
