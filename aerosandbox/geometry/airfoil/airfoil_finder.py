import functools
from typing import TYPE_CHECKING

import aerosandbox.numpy as np
from aerosandbox.geometry.airfoil.airfoil import Airfoil
from aerosandbox.numpy.typing import ArrayLike

if TYPE_CHECKING:
    import pandas as pd


def airfoil_names() -> list[str]:
    """
    Return the names of all airfoils in the database: about 2,200, mostly from the UIUC airfoil
    database.

    Returns
    -------
    list[str]
        The names, sorted. `asb.Airfoil(name)` gives the airfoil. This also makes any 4-digit NACA
        airfoil, such as "naca2412"; most of these are not in this list.
    """
    from aerosandbox import _asb_root

    airfoil_database_root = _asb_root / "geometry" / "airfoil" / "airfoil_database"

    return sorted(
        (path.stem for path in airfoil_database_root.glob("*.dat")), key=str.lower
    )


@functools.cache
def _load_database() -> tuple[list[Airfoil], np.ndarray]:
    """Return all airfoils in the database, and their thicknesses."""
    airfoils = [Airfoil(name) for name in airfoil_names()]
    return airfoils, np.array([af.max_thickness() for af in airfoils])


def find_airfoils(
    CL: ArrayLike,
    Re: ArrayLike,
    mach: ArrayLike = 0.0,
    min_thickness: float = 0.0,
    max_thickness: float = 1.0,
    min_CM: float = -np.inf,
    min_confidence: float = 0.9,
    **neuralfoil_options,
) -> "pd.DataFrame":
    """
    Find the airfoils in the database that have the least drag at the lift coefficients and Reynolds
    numbers that you want.

    Analyzes the airfoils with NeuralFoil, as `Airfoil.get_aero_from_neuralfoil()` does. This takes
    seconds; limits on the thickness make it faster. Check the airfoil that you choose, for example
    with `asb.XFoil`, and look at its polar beyond the design points.

    NeuralFoil analyzes a smooth fit to each airfoil. Some files have so few points that XFoil gives
    much more drag for the raw shape: 15 to 45% for "ea61009", with 27 points. To check and to build the
    shape that was analyzed, use `asb.Airfoil(name).to_kulfan_airfoil().to_airfoil()`.

    Parameters
    ----------
    CL : ArrayLike
        The lift coefficient of each design point [-]. To be sure that an airfoil does not stall
        early, add a design point with a high lift coefficient.
    Re : ArrayLike
        The Reynolds number of each design point, or one for all [-].
    mach : ArrayLike
        The Mach number of each design point, or one for all [-].
    min_thickness : float
        The smallest maximum thickness, as a fraction of the chord [-].
    max_thickness : float
        The largest maximum thickness, as a fraction of the chord [-].
    min_CM : float
        The lowest (most nose-down) moment coefficient about the quarter chord at any design point
        [-]. For example, -0.05 for a small tail, or 0 for a flying wing without sweep.
    min_confidence : float
        The lowest confidence that NeuralFoil may have in its results at any design point, from 0 to
        1 [-]. Where it is less confident, its results are less accurate.
    **neuralfoil_options
        Other arguments for `Airfoil.get_aero_from_neuralfoil()`, such as `n_crit` or `model_size`.

    Returns
    -------
    pd.DataFrame
        The airfoils that meet all limits, sorted by "CD". An airfoil that does not reach a lift
        coefficient, or only just, is left out. The columns:

        * "name": the name, for `asb.Airfoil(name)`.
        * "thickness": the maximum thickness, as a fraction of the chord.
        * "CD": the drag coefficient, as the mean of all design points.
        * "CM": the lowest moment coefficient of all design points.
        * "analysis_confidence": the lowest confidence of all design points.
        * "alpha_deg_0", "CD_0", "CM_0", "alpha_deg_1", ...: the angle of attack [degrees], the drag
          coefficient and the moment coefficient at each design point, in the order of `CL`.

    Examples
    --------
    An airfoil for a small glider that climbs slowly and cruises fast:

    >>> import aerosandbox as asb
    >>> airfoils = asb.find_airfoils(
    ...     CL=[0.9, 0.3],
    ...     Re=[100e3, 200e3],
    ...     min_thickness=0.08,
    ...     max_thickness=0.09,
    ...     min_CM=-0.06,
    ... )
    >>> best_airfoil = asb.Airfoil(airfoils["name"][0])

    If climbing matters more than cruising, sort them by your own measure:

    >>> airfoils["my_CD"] = 0.8 * airfoils["CD_0"] + 0.2 * airfoils["CD_1"]
    >>> airfoils = airfoils.sort_values("my_CD", ignore_index=True)
    """
    import pandas as pd

    from aerosandbox.aerodynamics.aero_3D.airfoil_stack import _AirfoilStack

    CLs, Res, machs = np.broadcast_arrays(*np.atleast_1d(CL, Re, mach))
    if CLs.ndim != 1 or len(CLs) == 0:
        raise ValueError("`CL`, `Re` and `mach` must be numbers or 1D arrays.")
    if not (np.all(np.isfinite(CLs)) and np.all(Res > 0) and np.all(machs >= 0)):
        raise ValueError("`CL` must be finite, `Re` positive, and `mach` not negative.")

    ### Load the airfoils that have the right thickness
    airfoils, thicknesses = _load_database()
    is_ok = (thicknesses >= min_thickness) & (thicknesses <= max_thickness)
    if not np.any(is_ok):
        raise ValueError(
            f"No airfoil has a thickness from {min_thickness} to {max_thickness}."
        )
    airfoils = [af for af, ok in zip(airfoils, is_ok) if ok]
    stack = _AirfoilStack(airfoils)

    def get_aero(alpha, Re, mach):
        return stack.get_aero_from_neuralfoil(
            alpha_deg=alpha * np.ones(len(airfoils)),
            Re=Re,
            mach=mach,
            **neuralfoil_options,
        )

    ### Find the angle of attack of all airfoils at each design point
    alpha_grid = np.arange(-14.0, 19.0, 2.0)

    @functools.cache
    def get_CL_grid(Re, mach):
        return np.stack([get_aero(alpha, Re, mach)["CL"] for alpha in alpha_grid])

    points = {}
    is_reached = np.ones(len(airfoils), dtype=bool)

    for i, (CL_i, Re_i, mach_i) in enumerate(zip(CLs, Res, machs)):
        # Bracket the first angle at which the lift rises to the wanted value, as [alpha, CL - CL_i]
        excess = get_CL_grid(Re_i, mach_i) - CL_i
        is_crossing = (excess[:-1] < 0) & (excess[1:] >= 0)
        is_reached &= np.any(is_crossing, axis=0)
        row, column = np.argmax(is_crossing, axis=0), np.arange(len(airfoils))
        low = np.stack([alpha_grid[row], excess[row, column]])
        high = np.stack([alpha_grid[row + 1], excess[row + 1, column]])

        # Narrow it down by regula falsi, with the Illinois rule: if the same end stays twice, halve
        # its value. This leaves an error in CL below about 2e-3, also near stall.
        was_low = None
        for _ in range(7):
            alpha = low[0] - low[1] * (high[0] - low[0]) / (high[1] - low[1])
            aero = get_aero(alpha, Re_i, mach_i)
            new = np.stack([alpha, aero["CL"] - CL_i])
            is_low = new[1] < 0
            low, high = np.where(is_low, new, low), np.where(is_low, high, new)
            if was_low is not None:
                low[1] *= np.where(~is_low & ~was_low, 0.5, 1)
                high[1] *= np.where(is_low & was_low, 0.5, 1)
            was_low = is_low

        points[i] = {"alpha_deg": alpha, **aero}

    def at_points(key):
        return np.stack([point[key] for point in points.values()])

    ### Make a table, and apply the other limits
    table = pd.DataFrame(
        {
            "name": [af.name for af in airfoils],
            "thickness": thicknesses[is_ok],
            "CD": np.mean(at_points("CD"), axis=0),
            "CM": np.min(at_points("CM"), axis=0),
            "analysis_confidence": np.min(at_points("analysis_confidence"), axis=0),
            **{
                f"{key}_{i}": point[key]
                for i, point in points.items()
                for key in ["alpha_deg", "CD", "CM"]
            },
        }
    )
    is_ok = np.ones(len(airfoils), dtype=bool)
    for meets_limit, limit in [
        (is_reached, "reaches every `CL`"),
        (table["CM"] >= min_CM, f"has a `CM` of at least {min_CM}"),
        (
            table["analysis_confidence"] >= min_confidence,
            f"has an analysis confidence of at least {min_confidence}",
        ),
    ]:
        if not np.any(is_ok & meets_limit):
            raise ValueError(
                f"Of the {np.sum(is_ok)} airfoils that meet the other limits so far, none {limit}."
            )
        is_ok &= meets_limit

    return table[is_ok].sort_values("CD", ignore_index=True)
