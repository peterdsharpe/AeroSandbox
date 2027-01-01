import aerosandbox.numpy as np


def reflect_over_XZ_plane(input_vector):
    """
    Mirror points from one side of the airplane to the other, by flipping their y-coordinates.

    Parameters
    ----------
    input_vector
        A vector [x, y, z], whose items may be arrays of a batch, or an array of vectors of shape (..., 3), such as
        (N, 3), to flip.

    Returns
    -------
    Array
        Vector with flipped sign on y-coordinate.
    """
    from aerosandbox.common import _as_vector_array

    if not isinstance(input_vector, (list, tuple)):  # (Also of CasADi, whose matrices are columns)
        input_vector = np.asarray(input_vector)
    return _as_vector_array(input_vector, "input_vector", rows_in_version_4=False) * np.array([1, -1, 1])
