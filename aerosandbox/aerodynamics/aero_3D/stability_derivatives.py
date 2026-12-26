import functools
import re
from typing import Any, Callable

import aerosandbox.numpy as np
from aerosandbox.common import (
    _float_results,
    _Results,
    _runs_on_batches,
    check_options,
    find_in,
    map_arrays,
    map_tensors,
)
from aerosandbox.performance import OperatingPoint


def _get_single_precision(x):
    """Return the type of the numbers in an array of PyTorch or JAX, if these are floats of less than double precision."""
    if np.library_of(x) in ("torch", "jax") and re.search(
        r"float(16|32)", str(x.dtype)
    ):
        return x.dtype
    return None


def _refuse_batches_of_geometry(subject: str, surfaces: list) -> None:
    """
    Raise an error for control surfaces with arrays, such as a batch of deflections. (The wings check their sizes.)
    """
    for name, part in [
        (attribute, surface)
        for surface in surfaces
        for attribute in ("deflection", "hinge_point")
    ]:
        shape = np.shape(getattr(part, name))
        if shape != ():
            raise ValueError(
                f"{subject} can't take a batch of airplanes, but here a {type(part).__name__} has a `{name}` of shape "
                f"{shape}. Make a loop over the airplanes, or use `torch.vmap()` or `jax.vmap()`. (`AeroBuildup` can "
                "take arrays of deflections.)"
            )


def _prepares_airplane(method: Callable) -> Callable:
    """
    Let a method of an analysis compute the reference values of its airplane only once, as they follow the geometry. Before,
    check the names of the airplane's options for this analysis.
    """

    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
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
            check_options(self, part)
        if not getattr(self, "_takes_batches_of_geometry", False):
            _refuse_batches_of_geometry(type(self).__name__, surfaces)
        self.airplane = airplane._with_fixed_references()
        try:
            return method(self, *args, **kwargs)
        finally:
            self.airplane = airplane

    return wrapped


class _StabilityDerivatives:
    """
    Adds `run_with_stability_derivatives()` to an aerodynamics analysis.

    Analyses that can share work between similar operating points override `_run_at()`.
    """

    # Whether arrays in the airplane, such as the deflections of control surfaces, can stand for a batch of airplanes
    _takes_batches_of_geometry = False

    _initial_vortex_strengths = (
        None  # Where an iterative solver starts. By default, it makes a guess.
    )

    @_runs_on_batches()
    @_prepares_airplane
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
        dtype = find_in(self, _get_single_precision)
        if dtype is not None:  # It has too few digits for the finite differences below
            analysis = map_tensors(np.change_precision, self)
            if find_in(analysis, _get_single_precision) is None:
                results = analysis.run_with_stability_derivatives(alpha, beta, p, q, r)
                results, attributes = map_tensors(
                    lambda x: np.change_precision(x, dtype), [results, vars(analysis)]
                )
                self.__dict__ = attributes | self.__dict__  # Those that `run()` sets
                return results

        is_needed = {"alpha": alpha, "beta": beta, "p": p, "q": q, "r": r}
        airplane = self.airplane
        # One radian of each. For the rates, this is the change of angle that they cause at b_ref / 2 or
        # c_ref / 2 from the center of rotation.
        radians = {
            "alpha": np.degrees(1),  # [degrees]
            "beta": np.degrees(1),
            "p": 2 * self.op_point.velocity / airplane.b_ref,  # [rad/s]
            "q": 2 * self.op_point.velocity / airplane.c_ref,
            "r": 2 * self.op_point.velocity / airplane.b_ref,
        }
        radians = {name: radian for name, radian in radians.items() if is_needed[name]}
        coefficients = ["CL", "CD", "CY", "Cl", "Cm", "Cn"]

        if find_in(self, np.library_of) is None and self._has_exact_derivatives():
            results, derivatives = self._run_with_derivatives(coefficients, radians)
        else:
            # Of the finite differences. JAX has only single precision by default.
            step = np.radians(0.001 if dtype is None else 0.03)

            incremented_op_points = {}
            for name, radian in radians.items():
                op_point = self.op_point.copy()
                # Don't use `+=`: the copy is shallow, so this would change the user's arrays.
                setattr(op_point, name, getattr(op_point, name) + step * radian)
                incremented_op_points[name] = op_point

            results, incremented_results = self._run_at(incremented_op_points)
            derivatives = {
                name: {
                    coefficient: (incremented_results[name][coefficient] - results[coefficient]) / step
                    for coefficient in coefficients
                }
                for name in radians
            }

        for name in radians:
            for coefficient in coefficients:
                results[coefficient + name[0]] = derivatives[name][coefficient]  # Such as "CLa"

            if name in ("alpha", "beta"):
                key, moment, force, length = {
                    "alpha": ("x_np", "Cma", "CLa", airplane.c_ref),
                    "beta": ("x_np_lateral", "Cnb", "CYb", airplane.b_ref),
                }[name]
                # Without any force, there is no neutral point.
                force = np.where(results[force] == 0, np.nan, results[force])
                results[key] = self.xyz_ref[0] - results[moment] / force * length

        return _Results(_float_results(results))

    def _has_exact_derivatives(self) -> bool:
        """Whether `run()` works on numbers with derivatives, see `_run_with_derivatives()`."""
        return True

    def _run_with_derivatives(
        self, coefficients: list[str], radians: dict
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """
        Run the analysis once, on numbers that carry their derivatives by changes of the operating point (automatic
        differentiation in forward mode, see `aerosandbox.numpy._dual`). These are exact.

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
        from aerosandbox.numpy import _dual

        k = len(radians)
        analysis = self.copy()
        analysis.op_point = self.op_point.copy()
        for i, (name, radian) in enumerate(radians.items()):
            value = getattr(self.op_point, name)
            shape = np.broadcast_shapes(np.shape(value), np.shape(radian))
            tangent = np.zeros((k,) + shape)
            tangent[i] = radian
            setattr(analysis.op_point, name, _dual.make(np.broadcast_to(value, shape), tangent))
        results = analysis.run()
        derivatives = {
            name: {
                coefficient: _dual.tangent_of(results[coefficient], k)[i]
                for coefficient in coefficients
            }
            for i, name in enumerate(radians)
        }
        # What `run()` sets, but as plain numbers
        attributes = map_arrays(_dual.get_value, vars(analysis), ("dual",))
        self.__dict__.update(
            {k: v for k, v in attributes.items() if k not in ("op_point", "airplane")}
        )
        return map_arrays(_dual.get_value, results, ("dual",)), derivatives

    def _run_at(
        self, incremented_op_points: dict[str, OperatingPoint]
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """
        Run the analysis at its operating point, and at others that are close to it.

        Parameters
        ----------
        incremented_op_points : dict[str, OperatingPoint]
            The other operating points. Each key is the name of the only attribute that differs.

        Returns
        -------
        tuple[dict[str, Any], dict[str, dict[str, Any]]]
            The results of `run()`, and at least the coefficients at each of the other points.
        """
        results = self.run()
        incremented_results = {}
        for name, op_point in incremented_op_points.items():
            analysis = self.copy()
            analysis.op_point = op_point
            # Past stall, there can be several solutions. So start from the one that was found.
            # (The `run()` of a subclass may not have any.)
            analysis._initial_vortex_strengths = getattr(self, "vortex_strengths", None)
            incremented_results[name] = analysis.run()
        return results, incremented_results
