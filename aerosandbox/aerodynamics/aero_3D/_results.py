"""
The results of the aerodynamic analyses of airplanes, by one table of names, units, and shapes: `docs/guides/results.qmd`.
"""

from typing import TYPE_CHECKING, Literal

import aerosandbox.numpy as np
from aerosandbox.common import _float_results, _Results

if TYPE_CHECKING:
    from aerosandbox.performance import OperatingPoint


def as_vectors(vector) -> np.ndarray:
    """Turn a list of the x, y, and z components of a vector into an array whose last axis is xyz."""
    return np.stack(np.broadcast_arrays(*vector), axis=-1)


class _ComponentLoads:
    """
    The loads of one part of an airplane, such as a wing, in all axes and as lift, drag, and moments: from its force
    `F_g` [N] and its moment `M_g` [Nm] in geometry axes, arrays of shape (..., 3), and its `op_point`.
    """

    op_point: "OperatingPoint"

    def _convert(self, vector, to_axes: Literal["body", "wind"]) -> np.ndarray:
        components = np.unstack(vector, axis=-1)
        return as_vectors(
            self.op_point.convert_axes(
                *components, from_axes="geometry", to_axes=to_axes
            )
        )

    F_b = property(
        lambda self: self._convert(self.F_g, "body"),
        doc="Force in body axes [N], (..., 3).",
    )
    F_w = property(
        lambda self: self._convert(self.F_g, "wind"),
        doc="Force in wind axes [N], (..., 3).",
    )
    M_b = property(
        lambda self: self._convert(self.M_g, "body"),
        doc="Moment in body axes [Nm], (..., 3).",
    )
    M_w = property(
        lambda self: self._convert(self.M_g, "wind"),
        doc="Moment in wind axes [Nm], (..., 3).",
    )
    L = property(lambda self: -self.F_w[..., 2], doc="Lift [N], in wind axes.")
    Y = property(lambda self: self.F_w[..., 1], doc="Side force [N], in wind axes.")
    D = property(lambda self: -self.F_w[..., 0], doc="Drag [N], in wind axes.")
    l_b = property(
        lambda self: self.M_b[..., 0],
        doc="Rolling moment [Nm], in body axes. Positive is roll-right.",
    )
    m_b = property(
        lambda self: self.M_b[..., 1],
        doc="Pitching moment [Nm], in body axes. Positive is nose-up.",
    )
    n_b = property(
        lambda self: self.M_b[..., 2],
        doc="Yawing moment [Nm], in body axes. Positive is nose-right.",
    )


def get_loads(op_point, F_g, M_g, airplane, **other_results) -> _Results:
    """
    Return the forces and moments in all axes, and their coefficients, from the force and the moment in geometry axes.

    `F_g` and `M_g` are lists of their x, y, and z components. Each other result is added, and for each drag, such as
    `D_profile`, its coefficient (`CD_profile`) too.
    """
    results = {"F_g": F_g, "M_g": M_g}
    for name, vector in (("F", F_g), ("M", M_g)):
        for axes in ("body", "wind"):
            results[f"{name}_{axes[0]}"] = op_point.convert_axes(
                *vector, from_axes="geometry", to_axes=axes
            )
    F_w, M_b = results["F_w"], results["M_b"]
    results |= {"L": -F_w[2], "Y": F_w[1], "D": -F_w[0]}
    results |= {"l_b": M_b[0], "m_b": M_b[1], "n_b": M_b[2]}

    qS = op_point.dynamic_pressure() * airplane.s_ref
    c, b = airplane.c_ref, airplane.b_ref
    results |= {"CL": results["L"] / qS, "CY": results["Y"] / qS}
    results |= {"CD": results["D"] / qS, "Cl": results["l_b"] / qS / b}
    results |= {"Cm": results["m_b"] / qS / c, "Cn": results["n_b"] / qS / b}

    for name in ("F_g", "F_b", "F_w", "M_g", "M_b", "M_w"):
        results[name] = as_vectors(results[name])
    for name, value in other_results.items():
        results[name] = value
        if name.startswith("D_"):
            results["C" + name] = value / qS
    return _Results(_float_results(results))
