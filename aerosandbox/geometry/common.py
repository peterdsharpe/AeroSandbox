import aerosandbox.numpy as np


def reflect_over_XZ_plane(input_vector):
    """
    Mirror points from one side of the airplane to the other, by flipping their y-coordinates.

    Parameters
    ----------
    input_vector
        A vector, or an array of vectors of shape (..., 3), such as (N, 3), to flip.

    Returns
    -------
    Array
        Vector with flipped sign on y-coordinate.
    """
    input_vector = np.asarray(input_vector)
    if input_vector.shape[-1:] != (3,):
        raise ValueError(
            f"`input_vector` must be a vector of x, y and z, or an array of them of shape (..., 3), not of shape "
            f"{input_vector.shape}."
        )
    return input_vector * np.array([1, -1, 1])
