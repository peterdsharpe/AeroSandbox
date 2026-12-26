"""
The results of the aerodynamic analyses of airplanes, by one table of names, units, and shapes: `docs/guides/results.qmd`.
"""

import aerosandbox.numpy as np
from aerosandbox.common import _float_results, _Results


def as_vectors(vector) -> np.ndarray:
    """Turn a list of the x, y, and z components of a vector into an array whose last axis is xyz."""
    return np.stack(np.broadcast_arrays(*vector), axis=-1)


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
