### This file contains an assortment of random airfoils to use
from aerosandbox._renamed import module_getattr
from aerosandbox.geometry.airfoil import Airfoil
import aerosandbox.numpy as np


def diamond_airfoil(
    t_over_c: float,
    n_points_per_panel=2,
) -> Airfoil:
    """
    Create a diamond (double-wedge) airfoil with a specified thickness-to-chord ratio.

    Parameters
    ----------
    t_over_c : float
        The thickness-to-chord ratio of the airfoil. [nondimensional]
    n_points_per_panel
        The number of coordinate points per face of the diamond.

    Returns
    -------
    Airfoil
        The diamond airfoil, as an AeroSandbox Airfoil object.
    """
    x_nondim = [1, 0.5, 0, 0.5, 1]
    y_nondim = [0, 1, 0, -1, 0]

    x = np.concatenate(
        [
            list(np.cosspace(a, b, n_points_per_panel))[:-1]
            for a, b in zip(x_nondim[:-1], x_nondim[1:])
        ]
        + [[x_nondim[-1]]]
    )
    y = np.concatenate(
        [
            list(np.cosspace(a, b, n_points_per_panel))[:-1]
            for a, b in zip(y_nondim[:-1], y_nondim[1:])
        ]
        + [[y_nondim[-1]]]
    )
    y = y * np.asarray(t_over_c / 2)

    coordinates = np.array([x, y]).T

    return Airfoil(
        name="Diamond",
        coordinates=coordinates,
    )


__getattr__ = module_getattr(
    globals(),
    gone={
        **{
            name: f'Use `asb.Airfoil("{airfoil}")` for its shape, and its `get_aero_from_neuralfoil()` for its lift and drag.'
            for name, airfoil in {
                "naca0008": "naca0008",
                "e216": "e216",
                "rae2822": "rae2822",
                "generic_airfoil": "naca0012",
                "generic_cambered_airfoil": "clarky",
            }.items()
        },
        "flat_plate": 'For its shape, use a thin airfoil, such as `asb.Airfoil("naca0001")`; for its lift and drag, '
        "`Cl_flat_plate()` and `Cf_flat_plate()` of `aerosandbox.library.aerodynamics`.",
    },
)
