import functools
import warnings
from typing import Any, Callable

import aerosandbox.numpy as np
from aerosandbox.numpy._dispatch import convert_like, jacobian_of
from aerosandbox.numpy._unsolved import NoValueYet
from aerosandbox.common import (
    _float_results,
    _Results,
    check_options,
    find_in,
    runs_on_batches,
)


def _get_own_airfoil_method(error: Exception) -> str | None:
    """Return the name of an airfoil's own `get_aero_from_neuralfoil()`, if it raised this error since it needs numbers."""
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


def _refuse_batches_of_geometry(subject: str, xsecs: list, surfaces: list) -> None:
    """Raise an error for an airplane with arrays where a part has a single number, such as a batch of deflections."""
    for name, part in [("chord", x) for x in xsecs] + [("twist", x) for x in xsecs] + [
        (attribute, surface)
        for surface in surfaces
        for attribute in ("deflection", "hinge_point")
    ]:
        shape = np.shape(getattr(part, name, 0.0))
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
            _refuse_batches_of_geometry(type(self).__name__, xsecs, surfaces)
        self.airplane = airplane._with_fixed_references()
        try:
            return method(self, *args, **kwargs)
        finally:
            self.airplane = airplane

    return wrapped


class _StabilityDerivatives:
    """
    Adds `run_with_stability_derivatives()` to an aerodynamics analysis.

    """

    # Whether arrays in the airplane, such as the deflections of control surfaces, can stand for a batch of airplanes
    _takes_batches_of_geometry = False

    _initial_vortex_strengths = (
        None  # Where an iterative solver starts. By default, it makes a guess.
    )

    @runs_on_batches()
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
        names = [name for name, needed in dict(alpha=alpha, beta=beta, p=p, q=q, r=r).items() if needed]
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
        coefficients = ["CL", "CD", "CY", "Cl", "Cm", "Cn"]

        results = self.run()
        if names:
            derivatives = self._get_derivatives(
                coefficients, {name: radians[name] for name in names}
            )
        for i, name in enumerate(names):
            for j, coefficient in enumerate(coefficients):
                results[coefficient + name[0]] = derivatives[j, ..., i]  # Such as "CLa"

            if name in ("alpha", "beta"):
                key, moment, force, length = {
                    "alpha": ("x_np", "Cma", "CLa", airplane.c_ref),
                    "beta": ("x_np_lateral", "Cnb", "CYb", airplane.b_ref),
                }[name]
                # Without any force, there is no neutral point.
                force = np.where(results[force] == 0, np.nan, results[force])
                results[key] = self.xyz_ref[0] - results[moment] / force * length

        return _Results(_float_results(results))

    def _get_derivatives(self, coefficients: list[str], radians: dict) -> np.ndarray:
        """
        Return the derivatives of results of `run()` by changes of the operating point, by automatic differentiation in
        forward mode, in the library of the inputs: CasADi for numbers and variables of an `Opti`.

        Parameters
        ----------
        coefficients : list[str]
            The keys of the results.
        radians : dict
            For each attribute of the operating point, the change of it that a change of 1 stands for.

        Returns
        -------
        np.ndarray
            The derivatives, of the shape (number of keys, ...the batch of operating points, number of attributes).
        """

        def get_coefficients(changes):
            analysis = self.copy()
            analysis.op_point = self.op_point.copy()
            for i, (name, radian) in enumerate(radians.items()):
                setattr(
                    analysis.op_point,
                    name,
                    getattr(self.op_point, name) + changes[i] * radian,
                )
            results = analysis.run()
            return np.stack([results[key] for key in coefficients])

        tensor = find_in(self, lambda x: x if np.library_of(x) in ("torch", "jax") else None)
        if tensor is not None:  # In their precision
            radians = {k: convert_like(v, tensor) for k, v in radians.items()}
        try:
            return jacobian_of(get_coefficients, np.zeros(len(radians)), like=tensor)
        except NoValueYet as error:
            method = _get_own_airfoil_method(error)
            if method is None:
                raise
        # Derivatives are exact, by the rule of AeroSandbox, except for black boxes: such as an airfoil's own method that
        # needs numbers, and may run another program. These are finite differences.
        warnings.warn(
            f"{method} needs numbers, so its stability derivatives come from finite differences; write it with "
            "np.where() for exact ones.",
            stacklevel=5,
        )
        step = np.radians(0.001)
        directions = np.eye(len(radians))
        return np.stack(
            [
                (get_coefficients(step * e) - get_coefficients(-step * e)) / (2 * step)
                for e in directions
            ],
            axis=-1,
        )
