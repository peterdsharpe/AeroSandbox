import aerosandbox.numpy as np


def reflect_over_XZ_plane(input_vector):
    """
    Mirror points from one side of the airplane to the other, by flipping their y-coordinates.

    Parameters
    ----------
    input_vector
        A vector or list of vectors to flip.

    Returns
    -------
    Array
        Vector with flipped sign on y-coordinate.
    """
    input_vector = np.asarray(input_vector)
    if input_vector.ndim not in (1, 2) or input_vector.shape[-1] != 3:
        raise ValueError(
            "The function expected either a 3-element vector or a Nx3 array!"
        )
    return input_vector * np.array([1, -1, 1])


def stack_attribute(xsecs: list, name: str) -> np.ndarray:
    """Return an attribute of all cross-sections, such as "chord", as an array with a value or a row for each."""
    shape = (3,) if name.startswith("xyz") else ()
    values = [getattr(xsec, name) for xsec in xsecs]
    for i, value in enumerate(values):
        if np.shape(value) != shape:
            raise ValueError(
                f"`xsecs[{i}].{name}` has the shape {np.shape(value)}, but it must be {'a vector of 3 numbers' if shape else 'a number'}. "
                "For several sizes, make an airplane for each."
            )
    # (`len()`, since users can replace the list by a NumPy array, as in `np.array(wing.xsecs)[mask]`)
    return np.array(values) if len(xsecs) else np.zeros((0, *shape))


def nonzero(x):
    """Return `x`, but 1 where it is zero, for a denominator where the numerator is zero, too."""
    return np.where(x == 0, 1, x)


def square_root(x):
    """Return the square root, but with a derivative of zero at zero, where it is infinite."""
    return np.where(x == 0, 0, nonzero(x) ** 0.5)


def fraction_between(x, a, b):
    """Return how far `x` is on the way from `a` to `b`: 0 up to `a`, and 1 from `b` on. If they are equal, it jumps."""
    return np.where(
        a == b,
        np.where(x > a, 1, 0),
        np.clip((x - a) / nonzero(b - a), 0, 1),
    )


def intersect_signed_distances(a, b, rounding=0.0):
    """
    Return the signed distance to what is inside of both `a` and `b`, two signed distances in directions that are normal to
    each other, such as from the side and from the end face of a cylinder. `rounding` > 0 rounds the edge, a bit to the
    inside, by about this distance.
    """
    if not (np.is_number(rounding) and np.all(rounding == 0)):
        return (a + b + ((a - b) ** 2 + rounding**2) ** 0.5) / 2
    outside = square_root(np.maximum(a, 0) ** 2 + np.maximum(b, 0) ** 2)
    return outside + np.minimum(np.maximum(a, b), 0)


def locate_between_xsecs(points, origins, normals, steps, has_length, is_open=False):
    """
    Return where points are along a body of cross-sections, whose sections are the last axis of the results.

    Parameters
    ----------
    points
        An array of shape (..., 3).
    origins, normals
        A point on the plane of each cross-section, and its normal vector.
    steps
        The vectors from each cross-section to the next one.
    has_length
        Whether each section has a length. (One without a length is a flat end or a step.)
    is_open
        Whether the body goes on before the first cross-section, as a wing does whose mirror image begins there. Then
        points before it count as in the first section.

    Returns
    -------
    tuple
        How far each point is on the way through each section (0 to 1), and its signed distance to the ends of the
        section. The plane between two sections is no surface, so inside of a section, only the ends of the body count.
    """
    heights = np.sum((points[..., None, :] - origins) * normals, axis=-1)
    after_start, before_end = heights[..., :-1], -heights[..., 1:]

    ### The body starts at the first section with a length, and ends at the last one. A step, a section without a
    ### length, is a face of the sections next to it, too. (Where the other cross-section of the step goes on, this
    ### is no surface, so there, points are a bit deeper inside than this says.)
    is_step = ~has_length
    has_start = is_step | (np.cumsum(has_length) == 1)
    has_start = has_start | np.concatenate([[False], is_step[:-1]])
    has_end = is_step | (np.cumsum(has_length[::-1])[::-1] == 1)
    has_end = has_end | np.concatenate([is_step[1:], [False]])

    FAR = 1e3  # Meters below the surface: deeper than in any airplane, so a plane between two sections never counts
    from_start = np.where((after_start < 0) | has_start, -after_start, -FAR)
    from_start = np.where(is_open & (np.arange(len(steps)) == 0), -FAR, from_start)
    from_end = np.where((before_end < 0) | has_end, -before_end, -FAR)

    ### The planes can be at an angle to each other
    after_start = after_start / nonzero(np.sum(normals[:-1] * steps, axis=-1))
    before_end = before_end / nonzero(np.sum(normals[1:] * steps, axis=-1))
    fractions = np.clip(after_start / nonzero(after_start + before_end), 0, 1)
    return fractions, np.maximum(from_start, from_end)


def _as_points(points):
    """Return points as an array of shape (..., 3), or raise an error."""
    points = np.asarray(points)
    if np.shape(points)[-1:] != (3,):
        raise ValueError(
            f"Points must have the shape (..., 3), with x, y, and z last, not {np.shape(points)}."
        )
    return points
