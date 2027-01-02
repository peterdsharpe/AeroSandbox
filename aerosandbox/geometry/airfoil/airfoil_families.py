import aerosandbox.numpy as np
from aerosandbox._callers import _user_stacklevel
from aerosandbox._files import _path
from aerosandbox.numpy._dispatch import decides_by_values, hold
import numpy as onp
import math
import re
import os
from typing import TYPE_CHECKING, Literal

from aerosandbox.numpy.typing import Array, Scalar, Vector, Vectorizable

if TYPE_CHECKING:
    from aerosandbox.geometry.airfoil import Airfoil

_default_n_points_per_side = 200


def _simplify_name(name: str) -> str:
    """Make "NACA 2412", "naca-2412" and "naca2412" the same name."""
    return re.sub(r"[\s_-]", "", name.lower())


def get_NACA_coordinates(
    name: str | None = None,
    n_points_per_side: int = _default_n_points_per_side,
    max_camber: Vectorizable | None = None,
    camber_loc: Vectorizable | None = None,
    thickness: Vectorizable | None = None,
) -> np.ndarray:
    """
    Return the coordinates of a 4-series NACA airfoil.

    Can EITHER specify `name`, or all three of `max_camber`, `camber_loc`, and `thickness` - not
    both.

    Parameters
    ----------
    name : str | None
        Name of the NACA airfoil, as a string (e.g., "naca2412"). If this is given, do not
        specify `max_camber`, `camber_loc`, or `thickness`.
    n_points_per_side : int
        Number of points per side of the airfoil (top/bottom).
    max_camber : float | None
        Maximum camber of the airfoil, as a fraction of chord (e.g., 0.02). If this is given,
        `camber_loc` and `thickness` must also be given, and `name` must not be.
    camber_loc : float | None
        The location of maximum camber, as a fraction of chord (e.g., 0.40).
    thickness : float | None
        The maximum thickness of the airfoil, as a fraction of chord (e.g., 0.12).

    Returns
    -------
    np.ndarray
        The coordinates of the airfoil as an Nx2 ndarray [x, y]. Arrays of `max_camber`, `camber_loc` and
        `thickness` broadcast together to a batch of airfoils, of shape `(..., N, 2)`.
    """
    ### Validate inputs
    name_specified = name is not None
    params_specified = [
        (max_camber is not None),
        (camber_loc is not None),
        (thickness is not None),
    ]

    if name_specified:
        if any(params_specified):
            raise ValueError(
                "Cannot specify both `name` and (`max_camber`, `camber_loc`, `thickness`) parameters - must be one or the other."
            )

        name = _simplify_name(name)

        if "naca" not in name:
            raise ValueError("Not a NACA airfoil - name must start with 'naca'!")

        nacanumber = name.split("naca")[1]
        if not nacanumber.isdigit():
            raise ValueError("Couldn't parse the number of the NACA airfoil!")

        if not len(nacanumber) == 4:
            raise NotImplementedError(
                "Only 4-digit NACA airfoils are currently supported!"
            )

        # Parse
        max_camber = int(nacanumber[0]) * 0.01
        camber_loc = int(nacanumber[1]) * 0.1
        thickness = int(nacanumber[2:]) * 0.01

    else:
        if max_camber is None or camber_loc is None or thickness is None:
            raise ValueError(
                "Must specify either `name` or all three (`max_camber`, `camber_loc`, `thickness`) parameters."
            )

    # Referencing https://en.wikipedia.org/wiki/NACA_airfoil#Equation_for_a_cambered_4-digit_NACA_airfoil
    # from here on out

    # Make uncambered coordinates
    # Arrays of parameters are a batch of airfoils, each with its points along the last axes
    is_batch = False
    if not all(isinstance(p, (int, float)) for p in (max_camber, camber_loc, thickness)):  # Arrays of their library
        max_camber, camber_loc, thickness = (np.asarray(p) for p in (max_camber, camber_loc, thickness))
        is_batch = any(np.ndim(p) != 0 for p in (max_camber, camber_loc, thickness))
        if is_batch:
            max_camber, camber_loc, thickness = (p[..., None] for p in (max_camber, camber_loc, thickness))
    x_t = np.cosspace(0, 1, n_points_per_side)  # Generate some cosine-spaced points
    y_t = (
        5
        * thickness
        * (
            +0.2969 * x_t**0.5
            - 0.1260 * x_t
            - 0.3516 * x_t**2
            + 0.2843 * x_t**3
            - 0.1015 * x_t**4  # 0.1015 is original, #0.1036 for sharp TE
        )
    )

    # Prevents divide by zero errors for things like naca0012's
    if isinstance(camber_loc, (int, float)):
        camber_loc = 0.5 if camber_loc == 0 else camber_loc
    elif is_batch or np.is_symbolic(camber_loc):
        camber_loc = np.where(camber_loc == 0, 0.5, camber_loc)
    elif camber_loc == 0:
        camber_loc = 0.5

    # Get camber
    y_c = np.where(
        x_t <= camber_loc,
        max_camber / camber_loc**2 * (2 * camber_loc * x_t - x_t**2),
        max_camber
        / (1 - camber_loc) ** 2
        * ((1 - 2 * camber_loc) + 2 * camber_loc * x_t - x_t**2),
    )

    # Get camber slope
    dycdx = np.where(
        x_t <= camber_loc,
        2 * max_camber / camber_loc**2 * (camber_loc - x_t),
        2 * max_camber / (1 - camber_loc) ** 2 * (camber_loc - x_t),
    )
    theta = np.arctan(dycdx)

    # Combine everything
    x_U = x_t - y_t * np.sin(theta)
    x_L = x_t + y_t * np.sin(theta)
    y_U = y_c + y_t * np.cos(theta)
    y_L = y_c - y_t * np.cos(theta)

    # Flip upper surface so it's back to front
    x_U, y_U = x_U[..., ::-1], y_U[..., ::-1]

    # Trim 1 point from lower surface so there's no overlap
    x_L, y_L = x_L[..., 1:], y_L[..., 1:]

    x = np.concatenate((x_U, x_L), axis=-1)
    y = np.concatenate((y_U, y_L), axis=-1)

    return np.stack((x, y), axis=-1)


def get_kulfan_coordinates(
    lower_weights: Vector = -0.2 * np.ones(8),
    upper_weights: Vector = 0.2 * np.ones(8),
    leading_edge_weight: Scalar = 0.0,
    TE_thickness: Scalar = 0.0,
    n_points_per_side: int = _default_n_points_per_side,
    N1: float = 0.5,
    N2: float = 1.0,
    *,
    enforce_continuous_LE_radius: bool = False,
) -> np.ndarray:
    """
    Given a set of Kulfan parameters, compute the coordinates of the resulting airfoil.

    This function is the inverse of `get_kulfan_parameters()`.

    Kulfan parameters are a highly-efficient and flexible way to parameterize the shape of an
    airfoil. The particular flavor of Kulfan parameterization used in AeroSandbox is the "CST
    with LEM" method, which is described in various papers linked in the References section
    below. In total, the Kulfan parameterization consists of:

    * A vector of weights corresponding to the lower surface of the airfoil
    * A vector of weights corresponding to the upper surface of the airfoil
    * A scalar weight corresponding to the strength of a leading-edge camber mode shape of the
      airfoil (optional)
    * The trailing-edge (TE) thickness of the airfoil (optional)

    These Kulfan parameters are also referred to as CST (Class/Shape Transformation) parameters.

    Parameters
    ----------
    lower_weights : Vector
        The Kulfan weights to use for the lower surface. Arrays of weights with leading axes, and of the other
        parameters, broadcast together to a batch of airfoils, whose coordinates are of shape `(..., N, 2)`.
    upper_weights : Vector
        The Kulfan weights to use for the upper surface.
    leading_edge_weight : Scalar
        The strength of the leading-edge camber mode shape of the airfoil.
    TE_thickness : Scalar
        The trailing-edge thickness to add, in terms of y/c.
    n_points_per_side : int
        The number of points to discretize with, when generating the coordinates.
    N1 : float
        The shape factor corresponding to the leading edge of the airfoil. See Notes for
        example values.
    N2 : float
        The shape factor corresponding to the trailing edge of the airfoil. See Notes for
        example values.
    enforce_continuous_LE_radius : bool
        Deprecated. Makes the first lower weight the opposite of the first upper one.

    Returns
    -------
    np.ndarray
        The coordinates of the airfoil as an Nx2 array.

    Notes
    -----
    Notes on N1, N2 (shape factor) combinations:

    * 0.5, 1: Conventional airfoil
    * 0.5, 0.5: Elliptic airfoil
    * 1, 1: Biconvex airfoil
    * 0.75, 0.75: Sears-Haack body (radius distribution)
    * 0.75, 0.25: Low-drag projectile
    * 1, 0.001: Cone or wedge airfoil
    * 0.001, 0.001: Rectangle, circular duct, or circular rod.

    References
    ----------
    References on Kulfan (CST) airfoils:

    * Kulfan, Brenda "Universal Parametric Geometry Representation Method" (2008). AIAA Journal
      of Aircraft. Describes the basic Kulfan (CST) airfoil parameterization. Mirrors:

        * https://arc.aiaa.org/doi/10.2514/1.29958
        * https://www.brendakulfan.com/_files/ugd/169bff_6738e0f8d9074610942c53dfaea8e30c.pdf
        * https://www.researchgate.net/publication/245430684_Universal_Parametric_Geometry_Representation_Method

    * Kulfan, Brenda "Modification of CST Airfoil Representation Methodology" (2020). Unpublished
      note. Describes the optional "Leading-Edge Modification" (LEM) addition to the Kulfan (CST)
      airfoil parameterization. Mirrors:

        * https://www.brendakulfan.com/_files/ugd/169bff_16a868ad06af4fea946d299c6028fb13.pdf
        * https://www.researchgate.net/publication/343615711_Modification_of_CST_Airfoil_Representation_Methodology

    * Masters, D.A. "Geometric Comparison of Aerofoil Shape Parameterization Methods" (2017).
      AIAA Journal. Compares the Kulfan (CST) airfoil parameterization to other airfoil
      parameterizations. Also has further notes on the LEM addition. Mirrors:

        * https://arc.aiaa.org/doi/10.2514/1.J054943
        * https://research-information.bris.ac.uk/ws/portalfiles/portal/91793513/SP_Journal_RED.pdf

    Examples
    --------
    To make a Kulfan (CST) airfoil, use the following syntax:

    >>> import aerosandbox as asb
    >>> from aerosandbox.geometry.airfoil.airfoil_families import get_kulfan_coordinates
    >>> coordinates = get_kulfan_coordinates(
    ...     lower_weights=np.array([-0.17, -0.12, -0.10, -0.08]),
    ...     upper_weights=np.array([0.20, 0.25, 0.20, 0.25]),
    ...     leading_edge_weight=0.1,
    ...     TE_thickness=0.002,
    ... )
    >>> airfoil = asb.Airfoil("My Airfoil Name", coordinates=coordinates)
    """
    if enforce_continuous_LE_radius:
        import warnings

        warnings.warn(
            "`enforce_continuous_LE_radius` is deprecated, and works until version 6. Leave it out, or set the first "
            "lower weight to minus the first upper one yourself.",
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )
        # Copy, so we don't mutate the caller's array or the shared default array.
        lower_weights = np.array(lower_weights)
        lower_weights[0] = -1 * upper_weights[0]

    x = np.cosspace(0, 1, n_points_per_side)  # Generate some cosine-spaced points

    # Class function
    C = (x) ** N1 * (1 - x) ** N2

    def shape_function(w):
        # Shape function (Bernstein polynomials), for weights along the last axis: leading axes are a batch
        n = np.shape(w)[-1]  # One more than the order of the Bernstein polynomials
        i = np.arange(n)[:, None]

        import scipy.special  # Slow to load, so only when used

        S_matrix = scipy.special.comb(n - 1, i) * x**i * (1 - x) ** (n - 1 - i)  # (n, len(x))
        S_x = np.sum(np.asarray(w)[..., :, None] * S_matrix, axis=-2)

        # Calculate y output
        y = C * S_x
        return y

    y_lower = shape_function(lower_weights)
    y_upper = shape_function(upper_weights)

    # Add trailing-edge (TE) thickness
    TE_thickness, leading_edge_weight = (np.asarray(p)[..., None] for p in (TE_thickness, leading_edge_weight))
    y_lower = y_lower - x * TE_thickness / 2
    y_upper = y_upper + x * TE_thickness / 2

    # Add Kulfan's leading-edge-modification (LEM)
    y_lower = y_lower + leading_edge_weight * (x) * (1 - x) ** (np.shape(lower_weights)[-1] + 0.5)
    y_upper = y_upper + leading_edge_weight * (x) * (1 - x) ** (np.shape(upper_weights)[-1] + 0.5)

    batch = np.broadcast_shapes(np.shape(y_upper)[:-1], np.shape(y_lower)[:-1])  # Of the weights of either side
    y_upper, y_lower = (y if np.shape(y)[:-1] == batch else y * np.ones(batch + np.shape(y)[-1:]) for y in (y_upper, y_lower))
    y = np.concatenate((y_upper[..., ::-1], y_lower[..., 1:]), axis=-1)
    x = np.concatenate((x[::-1], x[1:]))
    if np.ndim(y) > 1:  # The same x for each airfoil of a batch
        x = x * np.ones(np.shape(y))
    coordinates = np.stack((x, y), axis=-1)

    return coordinates


def _add_leading_edge(airfoil: "Airfoil", n_points_per_side: int = _default_n_points_per_side) -> "Airfoil":
    """
    Add the leading edge to the points of an airfoil, so that `Airfoil.normalize()` finds it, before a fit.

    It is the point of the surface that is farthest from the trailing edge, and mostly lies between two of the given points.
    With one of these as the leading edge, the angle of attack and the shape of the nose are wrong. If the points draw a
    polygon, it also adds points on its straight edges (`_with_points_on_straight_edges()`).
    """
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _kulfan_mode_shapes

    points = np.stack([airfoil.x(), airfoil.y()], axis=1)

    # A blunt trailing edge drawn closed, as a box that ends at the corner where it starts: the straight face that ends
    # there is the trailing edge if it lies between two corners that each turn by more than 45 degrees and is shorter
    # than the chord from its middle, and its far end is the other end of the outline. Else the chord would end at the
    # corner, and the fit would close the trailing edge. (A sharp trailing edge has no such face. If both ends have
    # one, as a square, it keeps its corner.)
    def decide(points) -> tuple[int, int]:
        if not np.is_number(points) or onp.any(points[0] != points[-1]):
            return 0, len(points)

        def count_face_edges(points, in_line) -> int:  # Of the face that ends at the last point, or 0 if none
            count = 1
            while count < len(points) - 3 and in_line[-count]:
                count += 1
            start = len(points) - 1 - count
            face, middle = points[-1] - points[start], (points[-1] + points[start]) / 2
            before, after = onp.stack([points[start] - points[start - 1], face]), onp.stack([face, points[1] - points[0]])
            is_short = face @ face < onp.max(onp.sum((points - middle) ** 2, axis=1))
            return count if onp.all(_is_corner(before, after)) and is_short else 0

        in_line = _in_line(points)
        first, last = count_face_edges(points[::-1], in_line[::-1]), count_face_edges(points, in_line)
        return (first, len(points) - last) if (first > 0) != (last > 0) else (0, len(points))

    with decides_by_values("The Kulfan fit of an airfoil"):
        first, last = hold(decide, points, message="whether the airfoil's outline closes across its trailing edge")
    points = points[first:last]

    # Follow its straight edges, as a plate's, by points on them (`_with_points_on_straight_edges()`), or the nose is
    # off where a long edge ends at it. They stay for the fit: here the points have their rounding, which tells which of
    # them lie on one line.
    points = _with_points_on_straight_edges(points, n_points_per_side)

    # Follow the surface through the farthest point and its neighbors along parabolas, by arc length. The columns are x, y
    # and the squared distance from the trailing edge.
    TE = (points[0] + points[-1]) / 2
    points = np.column_stack([points, np.sum((points - TE) ** 2, axis=1)])
    i = np.argmax(points[1:-1, 2]) + 1
    steps = np.diff(points[i - 1 : i + 2], axis=0)
    # The tiny numbers only matter for repeated points, and if all three points are equally far from the trailing edge.
    a, b = np.sqrt(np.sum(steps[:, :2] ** 2, axis=1) + 1e-12 * points[i, 2])
    before, after = steps[0] / a, steps[1] / b
    bend = before - after
    distance = (before[2] * b + after[2] * a) / (2 * (bend[2] + 1e-30))
    # A nose that turns by over 120 degrees in one point is a corner, and that point is its tip.
    distance *= np.clip(2 + 2 * np.dot(before[:2], after[:2]), 0, 1) ** 2

    def get_leading_edge(distance):
        change = distance * (before * b + after * a - distance * bend) / (a + b)
        return (points[i] + change)[:2]

    def get_errors_of_fit(distance):
        LE = get_leading_edge(distance)
        chord, vectors = TE - LE, points[:, :2] - LE
        # Not 0, where the slope of x ** 0.5 is infinite, which would make all derivatives NaN
        x = np.clip(vectors @ chord / (chord @ chord), 1e-30, 1)
        y = vectors @ np.array([-chord[1], chord[0]]) / (chord @ chord)
        is_upper = np.reshape(np.arange(len(x)) < i + (distance > 0), (-1, 1))
        modes, side = _kulfan_mode_shapes(x), np.where(is_upper, 1, -1)
        A = [modes[:, :8] * is_upper, modes[:, :8] * ~is_upper, modes[:, 8:]]
        A = np.concatenate([*A, side * np.reshape(x, (-1, 1))], axis=1)
        return y - A @ np.linalg.lstsq(A, y, rcond=1e-4)[0]

    # The parabolas are wrong if the nose is rounder on one side, and the farthest point can be the leading edge itself.
    # So go only the part of the distance, from 0 to 1, that gives the best fit. Real airfoils also have errors for other
    # reasons, so this part stays near 1 (standard deviation 0.02) unless the fit clearly says otherwise. That takes more
    # than 21 points: there are 19 unknowns, and the leading edge and one end of the trailing edge tell nothing.
    farthest, parabolas = get_errors_of_fit(0), get_errors_of_fit(distance)
    change = parabolas - farthest
    slope, curvature = parabolas @ change, change @ change + 1e-20
    smallest, spare = (
        parabolas @ parabolas - slope**2 / curvature,
        max(len(points) - 21, 0),
    )
    cut = slope * spare / (curvature * spare + smallest / 0.02**2 + 1e-20)
    distance *= 1 - np.clip(cut, 0, 1)
    LE = get_leading_edge(distance)

    # The ends of a blunt trailing edge lie above each other. If one is behind the other instead, a piece is missing.
    chord, end = TE - LE, points[0, :2] - TE
    behind, above = np.abs(end @ chord), np.abs(end[0] * chord[1] - end[1] * chord[0])
    if behind > np.maximum(0.01 * chord @ chord, 2 * above):
        raise ValueError(
            "The points of an airfoil must go around it, from trailing edge to trailing edge, but the first "
            "and the last one are far apart along the chord. If the trailing edge is sharp, give its point at both ends."
        )

    airfoil = airfoil.copy()
    i = int(i + (distance > 0))
    airfoil.coordinates = np.concatenate([points[:i, :2], LE[None, :], points[i:, :2]])
    return airfoil


def get_kulfan_parameters(
    coordinates: Array,
    n_weights_per_side: int = 8,
    N1: float = 0.5,
    N2: float = 1.0,
    n_points_per_side: int = _default_n_points_per_side,
    normalize_coordinates: bool = True,
    use_leading_edge_modification: bool = True,
    method: Literal["least_squares", "opti"] = "least_squares",
) -> dict[str, Vector | Scalar]:
    """
    Given a set of airfoil coordinates, reconstruct the Kulfan parameters for that airfoil.

    This is done via a curve fitting (optimization) process, and this function is the inverse of
    `get_kulfan_coordinates()`.

    Kulfan parameters are a highly-efficient and flexible way to parameterize the shape of an
    airfoil. The particular flavor of Kulfan parameterization used in AeroSandbox is the "CST
    with LEM" method, which is described in various papers linked in the References section
    below. In total, the Kulfan parameterization consists of:

    * A vector of weights corresponding to the lower surface of the airfoil
    * A vector of weights corresponding to the upper surface of the airfoil
    * A scalar weight corresponding to the strength of a leading-edge camber mode shape of the
      airfoil (optional)
    * The trailing-edge (TE) thickness of the airfoil (optional)

    These Kulfan parameters are also referred to as CST (Class/Shape Transformation) parameters.

    Parameters
    ----------
    coordinates : Array
        The coordinates of the airfoil as an Nx2 array.
    n_weights_per_side : int
        The number of Kulfan weights to use per side of the airfoil.
    N1 : float
        The shape factor corresponding to the leading edge of the airfoil. See Notes for
        example values.
    N2 : float
        The shape factor corresponding to the trailing edge of the airfoil. See Notes for
        example values.
    n_points_per_side : int
        The number of points to discretize with, when formulating the curve-fitting optimization
        problem. With "least_squares" and `normalize_coordinates`, the fit takes the given points, and if they draw a
        polygon, as a flat plate given by its corners, also points of its straight edges, at the x of this many
        cosine-spaced points.
    normalize_coordinates : bool
        Whether to normalize the coordinates before fitting: via `Airfoil.normalize()`, after adding
        the leading edge, which mostly lies between two of the points, and the points of straight edges (see
        `n_points_per_side`). Else the fit takes the coordinates as given.
    use_leading_edge_modification : bool
        Whether to include Kulfan's leading-edge modification (LEM) term in the fit.
    method : Literal["least_squares", "opti"]
        The fitting method to use, either "least_squares" or "opti".

    Returns
    -------
    dict[str, Vector | Scalar]
        A dictionary containing the Kulfan parameters. The keys are:

        * "lower_weights" (np.ndarray): The weights corresponding to the lower surface of the
          airfoil.
        * "upper_weights" (np.ndarray): The weights corresponding to the upper surface of the
          airfoil.
        * "TE_thickness" (float): The trailing-edge thickness of the airfoil.
        * "leading_edge_weight" (float): The strength of the leading-edge camber mode shape of
          the airfoil.

        These can be passed directly into `get_kulfan_coordinates()` to reconstruct the airfoil.

    Notes
    -----
    Notes on N1, N2 (shape factor) combinations:

    * 0.5, 1: Conventional airfoil
    * 0.5, 0.5: Elliptic airfoil
    * 1, 1: Biconvex airfoil
    * 0.75, 0.75: Sears-Haack body (radius distribution)
    * 0.75, 0.25: Low-drag projectile
    * 1, 0.001: Cone or wedge airfoil
    * 0.001, 0.001: Rectangle, circular duct, or circular rod.

    References
    ----------
    References on Kulfan (CST) airfoils:

    * Kulfan, Brenda "Universal Parametric Geometry Representation Method" (2008). AIAA Journal
      of Aircraft. Describes the basic Kulfan (CST) airfoil parameterization. Mirrors:

        * https://arc.aiaa.org/doi/10.2514/1.29958
        * https://www.brendakulfan.com/_files/ugd/169bff_6738e0f8d9074610942c53dfaea8e30c.pdf
        * https://www.researchgate.net/publication/245430684_Universal_Parametric_Geometry_Representation_Method

    * Kulfan, Brenda "Modification of CST Airfoil Representation Methodology" (2020). Unpublished
      note. Describes the optional "Leading-Edge Modification" (LEM) addition to the Kulfan (CST)
      airfoil parameterization. Mirrors:

        * https://www.brendakulfan.com/_files/ugd/169bff_16a868ad06af4fea946d299c6028fb13.pdf
        * https://www.researchgate.net/publication/343615711_Modification_of_CST_Airfoil_Representation_Methodology

    * Masters, D.A. "Geometric Comparison of Aerofoil Shape Parameterization Methods" (2017).
      AIAA Journal. Compares the Kulfan (CST) airfoil parameterization to other airfoil
      parameterizations. Also has further notes on the LEM addition. Mirrors:

        * https://arc.aiaa.org/doi/10.2514/1.J054943
        * https://research-information.bris.ac.uk/ws/portalfiles/portal/91793513/SP_Journal_RED.pdf

    Examples
    --------
    The following demonstrates the reversibility of this function:

    >>> import aerosandbox as asb
    >>> from aerosandbox.geometry.airfoil.airfoil_families import get_kulfan_parameters
    >>>
    >>> af = asb.Airfoil("dae11")  # A conventional airfoil
    >>> params = get_kulfan_parameters(
    >>>     coordinates=af.coordinates,
    >>> )
    >>> af_reconstructed = asb.Airfoil(
    >>>     name="Reconstructed Airfoil",
    >>>     coordinates=get_kulfan_coordinates(
    >>>         **params
    >>>     )
    >>> )
    """
    from aerosandbox.geometry.airfoil import Airfoil

    if method == "opti":
        from aerosandbox.optimization import Opti

        target_airfoil = Airfoil(
            name="Target Airfoil", coordinates=coordinates
        ).repanel(n_points_per_side=n_points_per_side)

        if normalize_coordinates:
            target_airfoil = _add_leading_edge(target_airfoil).normalize()

        x = np.cosspace(0, 1, n_points_per_side)
        target_thickness = target_airfoil.local_thickness(x_over_c=x)
        target_camber = target_airfoil.local_camber(x_over_c=x)

        target_y_upper = target_camber + target_thickness / 2
        target_y_lower = target_camber - target_thickness / 2

        # Class function
        C = (x) ** N1 * (1 - x) ** N2

        def shape_function(w):
            # Shape function (Bernstein polynomials)
            N = np.length(w) - 1  # Order of Bernstein polynomials

            import scipy.special  # Slow to load, so only when used

            K = scipy.special.comb(
                N, np.arange(N + 1)
            )  # Bernstein polynomial coefficients

            dims = (np.length(w), np.length(x))

            def wide(vector):
                return np.tile(np.reshape(vector, (1, dims[1])), (dims[0], 1))

            def tall(vector):
                return np.tile(np.reshape(vector, (dims[0], 1)), (1, dims[1]))

            S_matrix = (
                tall(K)
                * wide(x) ** tall(np.arange(N + 1))
                * wide(1 - x) ** tall(N - np.arange(N + 1))
            )  # Bernstein polynomial coefficients * weight matrix
            S_x = np.sum(tall(w) * S_matrix, axis=0)

            # Calculate y output
            y = C * S_x
            return y

        opti = Opti()
        lower_weights = opti.variable(init_guess=0, shape=n_weights_per_side)
        upper_weights = opti.variable(init_guess=0, shape=n_weights_per_side)
        TE_thickness = opti.variable(init_guess=0, lower=0)
        if use_leading_edge_modification:
            leading_edge_weight = opti.variable(init_guess=0)
        else:
            leading_edge_weight = 0

        y_lower = shape_function(lower_weights)
        y_upper = shape_function(upper_weights)

        # Add trailing-edge (TE) thickness
        y_lower -= x * TE_thickness / 2
        y_upper += x * TE_thickness / 2

        # Add Kulfan's leading-edge-modification (LEM)
        y_lower += (
            leading_edge_weight * (x) * (1 - x) ** (np.length(lower_weights) + 0.5)
        )
        y_upper += (
            leading_edge_weight * (x) * (1 - x) ** (np.length(upper_weights) + 0.5)
        )

        opti.minimize(
            np.sum((y_lower - target_y_lower) ** 2)
            + np.sum((y_upper - target_y_upper) ** 2)
        )

        sol = opti.solve(verbose=False)

        return {
            "lower_weights": sol(lower_weights),
            "upper_weights": sol(upper_weights),
            "TE_thickness": sol(TE_thickness),
            "leading_edge_weight": sol(leading_edge_weight),
        }

    elif method == "least_squares":
        """

        The goal here is to set up this fitting problem as a least-squares problem (likely an overconstrained one,
        but keeping it general for now. This will then be solved with np.linalg.lstsq(A, b), where A will (likely)
        not be square.

        The columns of the A matrix will correspond to our unknowns, which are going to be a 1D vector `x` packed in as:
            * lower_weights from 0 to n_weights_per_side - 1
            * upper_weights from 0 to n_weights_per_side - 1
            * leading_edge_weight
            * trailing_edge_thickness

        See `get_kulfan_coordinates()` for more details on the meaning of these variables.

        The rows of the A matrix will correspond to each row of the given airfoil coordinates (i.e., a single vertex
        on the airfoil). The idea here is to express each vertex as a linear combination of the unknowns, and then
        solve for the unknowns that minimize the error between the given airfoil coordinates and the reconstructed
        airfoil coordinates.

        """

        if normalize_coordinates:
            airfoil = Airfoil(name="Target Airfoil", coordinates=coordinates)
            coordinates = _add_leading_edge(airfoil, n_points_per_side).normalize()._known_coordinates()

        n_coordinates = np.length(coordinates)

        x = coordinates[:, 0]
        y = coordinates[:, 1]

        x_min, x_max, x_TE = (np.get_value(v) for v in (np.min(x), np.max(x), (x[0] + x[-1]) / 2))
        # With its trailing edge at x = 1, points may lie behind it if the point farthest back is an end of the outline,
        # as the far corner of a box, whose chord runs from a corner of its flat nose, the point farthest from the
        # trailing edge. Elsewhere, as the corner of a slanted face, they say that the outline should start there.
        is_normalized = x_min >= -0.01 and abs(x_TE - 1) <= 0.01
        is_behind = x_max > 1.01 and not (is_normalized and np.get_value(np.argmax(x)) in (0, n_coordinates - 1))
        if x_min < -0.01 or is_behind:
            cure = "Use `normalize_coordinates=True`"
            if is_normalized:  # But for points behind the trailing edge
                cure = "Start its outline at its trailing edge, its point farthest back"
            raise ValueError(
                f"The airfoil goes from x = {x_min:.3g} to x = {x_max:.3g}, but should go from 0 to 1. {cure}."
            )

        LE_index = np.argmin(x)
        x = np.maximum(x, 0)  # Repaneling can move the leading edge to about -1e-5
        is_upper = np.arange(len(x)) <= LE_index

        # Class function
        # The slope of x ** 0.5 is infinite at x = 0, which would make all derivatives NaN
        C = np.where(x > 0, np.where(x > 0, x, 1) ** N1 * (1 - x) ** N2, 0)

        # Shape function (Bernstein polynomials)
        N = n_weights_per_side - 1  # Order of Bernstein polynomials

        import scipy.special  # Slow to load, so only when used

        K = scipy.special.comb(N, np.arange(N + 1))  # Bernstein polynomial coefficients

        dims = (n_weights_per_side, n_coordinates)

        def wide(vector):
            return np.tile(np.reshape(vector, (1, dims[1])), (dims[0], 1))

        def tall(vector):
            return np.tile(np.reshape(vector, (dims[0], 1)), (1, dims[1]))

        S_matrix = (
            tall(K)
            * wide(x) ** tall(np.arange(N + 1))
            * wide(1 - x) ** tall(N - np.arange(N + 1))
        )  # Bernstein polynomial coefficients * weight matrix

        leading_edge_weight_row = x * np.maximum(1 - x, 0) ** (n_weights_per_side + 0.5)

        trailing_edge_thickness_row = np.where(is_upper, x / 2, -x / 2)

        A = np.concatenate(
            [
                np.where(wide(is_upper), 0, wide(C) * S_matrix).T,
                np.where(wide(is_upper), wide(C) * S_matrix, 0).T,
                np.reshape(leading_edge_weight_row, (n_coordinates, 1)),
                np.reshape(trailing_edge_thickness_row, (n_coordinates, 1)),
            ],
            axis=1,
        )

        b = y

        # Solve least-squares problem
        # Leave out combinations of weights that hardly change the shape: those with a singular value below 1e-4 of the
        # largest. The points of an airfoil with fewer than about 23 of them do not determine these, so the weights would
        # become huge. (No airfoil in the database has a singular value below 4e-4 of the largest.)
        x, _, _, _ = np.linalg.lstsq(A, b, rcond=1e-4)

        # If you got a negative trailing-edge thickness, then resolve the problem with a TE_thickness = 0 constraint.
        if not (np.is_number(x) and x[-1] >= 0):
            closed, _, _, _ = np.linalg.lstsq(A[:, :-1], b, rcond=1e-4)
            x = np.where(x[-1] < 0, np.concatenate([closed, [0]]), x)

        return {
            "lower_weights": x[:n_weights_per_side],
            "upper_weights": x[n_weights_per_side : 2 * n_weights_per_side],
            "TE_thickness": x[-1],
            "leading_edge_weight": x[-2],
        }

    else:
        raise ValueError(f"Invalid method '{method}'.")


def _in_line(points: onp.ndarray) -> onp.ndarray:
    """
    Whether each point but the ends lies on the line through its neighbors, between them and apart from them, to the
    rounding of the coordinates: within the step of their last decimal, as 1e-4 for 0.0125, or for numbers that no
    decimal rounds, within 64 steps of float64 at the largest of them.
    """
    scaled = points[..., None] * 10.0 ** onp.arange(16)  # The number of decimals: the first k that rounds them all
    is_rounded = onp.all(onp.abs(scaled - onp.rint(scaled)) <= 1e-6, axis=(0, 1))
    decimals = int(onp.argmax(is_rounded)) if onp.any(is_rounded) else 16
    tolerance = max(10.0**-decimals, 64 * onp.finfo(float).eps * onp.max(onp.abs(points), initial=0))
    before, after, span = points[1:-1] - points[:-2], points[2:] - points[1:-1], points[2:] - points[:-2]
    off = onp.abs(span[:, 0] * before[:, 1] - span[:, 1] * before[:, 0])  # The distance times the length of the span
    is_apart = (onp.hypot(*before.T) > tolerance) & (onp.hypot(*after.T) > tolerance)
    return (off <= tolerance * onp.hypot(*span.T)) & (onp.sum(before * after, axis=1) > 0) & is_apart


def _is_corner(before: onp.ndarray, after: onp.ndarray) -> onp.ndarray:
    """Whether an outline turns by more than 45 degrees from each edge `before` to the one `after` (vectors in rows)."""
    lengths = onp.hypot(*before.T) * onp.hypot(*after.T)
    return onp.sum(before * after, axis=1) < math.cos(math.radians(45)) * lengths


def _straight_edges(points: onp.ndarray, x: onp.ndarray, y: onp.ndarray) -> onp.ndarray:
    """
    Which edges of the outline `points`, at these x/c and y/c, the Kulfan fit should follow as the straight lines that
    they are drawn as, since its weights are free between few points. All, if the points say that the outline is drawn
    as a polygon:
    - they are all corners, where it turns by more than 45 degrees (`_is_corner()`), but its ends, as of a plate or a
      box given by its corners, whose fits were 231% and 36% thick for 2% and 20%; or
    - the fit of them alone leaves the outline by more than its thickness, where the outline, with straight edges, is
      thicker than 0.1% of the chord (NeuralFoil's tolerance) and its sides don't cross by as much, as for a plate with
      a flap given by 3 to 10 points a side (not a sail of no thickness, whose fit is better: its sides cross so);
    and those of a side whose points all lie on lines, three or more in a row (`_in_line()`), but at the corners between
    these and at edges steeper than 45 degrees, as the stations of a plate, a diamond or a flat bottom, or that is one
    edge but steeper ones, as a flat bottom given by its ends. A smooth airfoil, given by at least 4 points a side, is
    none of these, nor one with flat parts: there the points of a line would outweigh the few of its nose in the fit.
    """
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _CROSSING_TOLERANCE, _kulfan_mode_shapes

    nose, is_steep = int(onp.argmin(x)), onp.abs(onp.diff(y)) > onp.abs(onp.diff(x))
    is_upper = onp.arange(len(x) - 1) < nose  # Of each edge

    def of_sides(is_true: onp.ndarray) -> onp.ndarray:  # For each edge, how many edges of its side are
        return onp.where(is_upper, onp.sum(is_true & is_upper), onp.sum(is_true & ~is_upper))

    in_line = _in_line(points)
    is_drawn = (of_sides(~(onp.append(in_line, False) | onp.insert(in_line, 0, False) | is_steep)) == 0) | (
        of_sides(~is_steep) == 1
    )
    if onp.all(is_drawn) or onp.all(_is_corner(points[1:-1] - points[:-2], points[2:] - points[1:-1])):
        return onp.full(len(x) - 1, True)

    # The fit leaves the outline by that much only between points far apart: on edges that span more than 1/16 in
    # sqrt(x/c) (0.106 or more where it did, of some 20,000 shapes by 3 to 400 points), so it is looked at only there.
    is_long = onp.abs(onp.diff(onp.sqrt(x))) > 1 / 16
    if not onp.any(is_long):
        return is_drawn

    def modes(x, is_upper):  # Of the weights of each side, the leading-edge weight and the trailing-edge thickness
        shapes, is_upper = _kulfan_mode_shapes(x), onp.reshape(is_upper, (-1, 1))
        thickness = onp.where(is_upper[:, 0], x, -x) / 2
        return onp.column_stack([shapes[:, :8] * is_upper, shapes[:, :8] * ~is_upper, shapes[:, 8:], thickness])

    weights = onp.linalg.lstsq(modes(x, onp.arange(len(x)) < nose), y, rcond=1e-4)[0]
    along = onp.linspace(0, 1, 11)[1:-1]
    on_edges = [v[:-1][is_long, None] + onp.diff(v)[is_long, None] * along for v in (x, y)]  # 9 points inside each
    fit = modes(onp.ravel(on_edges[0]), onp.repeat(is_upper[is_long], len(along))) @ weights
    off = onp.max(onp.abs(onp.reshape(fit, on_edges[0].shape) - on_edges[1]))
    xy = onp.stack([x, y])
    sides = (onp.interp(x, *side[:, onp.argsort(side[0], kind="stable")]) for side in (xy[:, nose::-1], xy[:, nose:]))
    thickness = next(sides) - next(sides)
    is_off = -_CROSSING_TOLERANCE < onp.min(thickness) and _CROSSING_TOLERANCE < onp.max(thickness) < off
    return onp.full(len(x) - 1, True) if is_off else is_drawn


def _with_points_on_straight_edges(
    points: Array, n_points_per_side: int = _default_n_points_per_side
) -> Array:
    """
    Return the outline `points` with more points on its edges that are straight as drawn (`_straight_edges()`): where
    the x of `n_points_per_side` cosine-spaced points crosses them, as the method "opti" samples the shape. Here x and y
    are taken along the line from the point farthest from the trailing edge to it, and across, as fractions of its
    length.
    """

    def get_frame(points, np):
        TE = (points[0] + points[-1]) / 2
        farthest = points[np.argmax(np.sum((points - TE) ** 2, axis=1))]
        chord, vectors = TE - farthest, points - farthest
        across = chord[0] * vectors[:, 1] - chord[1] * vectors[:, 0]
        return vectors @ chord / (chord @ chord), across / (chord @ chord)

    def decide(points) -> tuple[tuple[int, int], ...]:
        if not np.is_number(points):  # In a batch of `vmap()` whose cases differ: the points alone, as before 5.0
            return ()
        points = onp.asarray(points, dtype=float)
        x, y = get_frame(points, onp)
        x = onp.clip(x, 0, 1)
        is_drawn = _straight_edges(points, x, y)
        if not onp.any(is_drawn):
            return ()
        spacing = np.cosspace(0, 1, n_points_per_side)
        inside = [
            (i, onp.flatnonzero((spacing > min(x[i], x[i + 1])) & (spacing < max(x[i], x[i + 1]))))
            for i in onp.flatnonzero(is_drawn)
        ]
        # On edges that span two of these x or more: so again on none where points were added here
        return tuple((int(i), int(j)) for i, js in inside if len(js) > 1 for j in js[:: 1 if x[i + 1] > x[i] else -1])

    with decides_by_values("The Kulfan fit of an airfoil"):
        crossings = hold(decide, points, message="which edges of the airfoil are straight as drawn")
    if len(crossings) == 0:
        return points
    x = get_frame(points, np)[0]
    edges, indices = onp.array(crossings).T
    along = (np.cosspace(0, 1, n_points_per_side)[indices] - x[edges]) / (x[edges + 1] - x[edges])
    added = points[edges] + np.reshape(along, (-1, 1)) * (points[edges + 1] - points[edges])
    order = onp.argsort(onp.concatenate([onp.arange(len(points)), edges + 0.5]), kind="stable")
    return np.concatenate([points, added])[order]


def get_coordinates_from_raw_dat(raw_text: list[str]) -> np.ndarray:
    """
    Return an Nx2 ndarray of airfoil coordinates from the raw text of an airfoil *.dat file.

    Reads both common formats: Selig's, with one list of points from the upper trailing edge
    around the leading edge to the lower trailing edge; and Lednicer's, with the number of
    points on each surface, and then each surface from its leading edge to its trailing edge.

    Parameters
    ----------
    raw_text : list[str]
        A list of strings, where each string is one line of the *.dat file. One good way to get
        this input is to read the file via the `with open(file, "r") as file:`,
        `file.readlines()` interface.

    Returns
    -------
    np.ndarray
        An Nx2 ndarray of airfoil coordinates [x, y], in the order of the Selig format.
    """
    raw_coordinates: list[list[float]] = []

    def parse_line(line: str) -> list[float] | None:
        """Parse a single line of a *.dat file into [x, y] floats, or None if not parseable."""
        line_split = re.split(r"[;|,|\s|\t]", line)
        line_items = [s for s in line_split if s != ""]
        if len(line_items) != 2:
            return None
        try:
            return [float(line_items[0]), float(line_items[1])]
        except ValueError:
            return None

    for line in raw_text:
        parsed_line = parse_line(line)
        if parsed_line is not None:
            raw_coordinates.append(parsed_line)

    if len(raw_coordinates) == 0:
        raise ValueError("Could not read any coordinates from the `raw_text` input!")

    coordinates = np.array(raw_coordinates)

    def is_lednicer(rows) -> bool:
        """Return whether the first line has the number of points on each surface."""
        return rows[0].sum() == len(rows) - 1

    # A title of two numbers, such as "64 215", is not a point: these are much larger than all coordinates.
    if len(coordinates) > 3 and not is_lednicer(coordinates):
        if np.abs(coordinates[0]).max() > 10 * np.abs(coordinates[2:]).max():
            coordinates = coordinates[1:]

    if is_lednicer(coordinates):
        upper, lower = np.split(coordinates[1:], [int(coordinates[0, 0])])
        return np.concatenate([upper[::-1], lower[1:]])  # Both have the leading edge

    return coordinates


def get_file_coordinates(filepath: str | os.PathLike) -> np.ndarray:
    """
    Load airfoil coordinates from a *.dat file on disk.

    Parameters
    ----------
    filepath : str | os.PathLike
        The filepath to read the coordinates from. If this file is not found, `{filepath}.dat`
        is also tried.

    Returns
    -------
    np.ndarray
        The coordinates of the airfoil as an Nx2 ndarray [x, y].

    Raises
    ------
    FileNotFoundError
        If neither `filepath` nor `{filepath}.dat` are found and readable.
    ValueError
        If a file was found, but no coordinates could be read from it.
    """
    possible_errors = (FileNotFoundError, UnicodeDecodeError)

    if isinstance(filepath, np.ndarray):
        raise TypeError("`filepath` should be a string or os.PathLike object.")
    if isinstance(filepath, (str, os.PathLike)):
        filepath = _path(filepath)

    try:
        with open(filepath, "r") as f:
            raw_text = f.readlines()
    except possible_errors:
        try:
            with open(f"{filepath}.dat", "r") as f:
                raw_text = f.readlines()
        except possible_errors as e:
            raise FileNotFoundError(
                f" Neither '{filepath}' nor '{filepath}.dat' were found and readable."
            ) from e

    try:
        return get_coordinates_from_raw_dat(raw_text)
    except ValueError:
        raise ValueError("File was found, but could not read any coordinates!")


def get_UIUC_coordinates(name: str = "dae11") -> np.ndarray:
    """
    Return the coordinates of a specified airfoil in the UIUC airfoil database.

    Parameters
    ----------
    name : str
        Name of the airfoil to retrieve from the UIUC database. If there is no exact match,
        this ignores case, spaces, hyphens and underscores: "Clark Y" gives "clarky".

    Returns
    -------
    np.ndarray
        The coordinates of the airfoil as an Nx2 ndarray [x, y].
    """
    from aerosandbox import _asb_root

    airfoil_database_root = _asb_root / "geometry" / "airfoil" / "airfoil_database"

    paths = [airfoil_database_root / name, airfoil_database_root / f"{name}.dat"]
    path = next((path for path in paths if path.is_file()), None)

    if path is None:
        similar = [
            path
            for path in sorted(airfoil_database_root.glob("*.dat"))
            if _simplify_name(path.stem) == _simplify_name(name)
        ]
        if not similar:
            raise FileNotFoundError(
                f"No airfoil named '{name}' was found in the UIUC airfoil database."
            )
        # If several match, prefer the one that differs only in case.
        path = min(similar, key=lambda path: path.stem.lower() != name.lower())

    with open(path) as f:
        return get_coordinates_from_raw_dat(f.readlines())


if __name__ == "__main__":
    import aerosandbox as asb
    import aerosandbox.numpy as np

    af = asb.Airfoil("e377").normalize()
    af.draw(backend="plotly")

    kulfan_params = get_kulfan_parameters(
        coordinates=af.coordinates,
        n_weights_per_side=8,
    )

    af_reconstructed = asb.Airfoil(
        name="Reconstructed Airfoil",
        coordinates=get_kulfan_coordinates(**kulfan_params),
    )
    af_reconstructed.draw(backend="plotly")

    print(kulfan_params)
    print(af.jaccard_similarity(af_reconstructed))
