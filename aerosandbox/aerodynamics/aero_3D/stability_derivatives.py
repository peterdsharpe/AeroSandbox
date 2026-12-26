from typing import Any

import aerosandbox.numpy as np
from aerosandbox.common import _float_results
from aerosandbox.performance import OperatingPoint


class _StabilityDerivatives:
    """
    Adds `run_with_stability_derivatives()` to an aerodynamics analysis.

    Analyses that can share work between similar operating points override `_run_at()`.
    """

    _initial_vortex_strengths = (
        None  # Where an iterative solver starts. By default, it makes a guess.
    )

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
        is_needed = {"alpha_deg": alpha, "beta_deg": beta, "p": p, "q": q, "r": r}
        airplane = self.airplane
        # One radian of each. For the rates, this is the change of angle that they cause at b_ref / 2 or
        # c_ref / 2 from the center of rotation.
        radians = {
            "alpha_deg": np.degrees(1),
            "beta_deg": np.degrees(1),
            "p": 2 * self.op_point.velocity / airplane.b_ref,  # [rad/s]
            "q": 2 * self.op_point.velocity / airplane.c_ref,
            "r": 2 * self.op_point.velocity / airplane.b_ref,
        }
        step = np.radians(0.001)  # Of the finite differences

        incremented_op_points = {}
        for name, radian in radians.items():
            if is_needed[name]:
                op_point = self.op_point.copy()
                # Don't use `+=`: the copy is shallow, so this would change the user's arrays.
                setattr(op_point, name, getattr(op_point, name) + step * radian)
                incremented_op_points[name] = op_point

        results, incremented_results = self._run_at(incremented_op_points)

        for name in incremented_op_points:
            for coefficient in ["CL", "CD", "CY", "Cl", "Cm", "Cn"]:
                results[coefficient + name[0]] = (  # Such as "CLa"
                    incremented_results[name][coefficient] - results[coefficient]
                ) / step

            if name in ("alpha_deg", "beta_deg"):
                key, moment, force, length = {
                    "alpha_deg": ("x_np", "Cma", "CLa", airplane.c_ref),
                    "beta_deg": ("x_np_lateral", "Cnb", "CYb", airplane.b_ref),
                }[name]
                # Without any force, there is no neutral point.
                force = np.where(results[force] == 0, np.nan, results[force])
                results[key] = self.xyz_ref[0] - results[moment] / force * length

        return _float_results(results)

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
