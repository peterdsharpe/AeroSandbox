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
