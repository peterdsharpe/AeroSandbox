import aerosandbox.numpy as np


def softmax_scalefree(x: np.ndarray) -> float:
    """
    Compute a smooth maximum of the elements of `x`, which are not negative, with a softness that scales with them.

    This is their 100-norm, `(sum(x_i ** 100)) ** (1 / 100)`: a softmax of their logarithms with a softness of 0.01, so 1%
    of the largest element, as in AeroSandbox 4.6. It is above the largest by at most a factor of N ** 0.01, for N equal
    elements, and an optimizer can differentiate it everywhere (an element of 1e-6 is added, so that this holds also if all
    are zero). Taking 1% of the largest element as the softness of a softmax of the elements themselves would give the
    result a kink where another element becomes the largest.

    Note: this is intentionally NOT the same function as `aerosandbox.numpy.softmax_scalefree`,
    despite the shared name. That function takes `*args` and scales its softness by the L2 norm of
    the inputs; this one takes a single vector and scales by its largest element. The two give
    (slightly) different numerical results, so they cannot be interchanged without changing
    AeroBuildup outputs.

    Parameters
    ----------
    x : np.ndarray
        A vector of values to take the smooth maximum of, each zero or positive.

    Returns
    -------
    float
        The smooth maximum of the values in `x`.
    """
    if len(x) == 1:
        return x[0]
    x = np.concatenate([np.ones_like(x[:1]) * 1e-6, x])
    # The largest element cancels out, also in the derivatives. It only keeps the powers in the range of floats.
    largest = np.max(x)
    return largest * np.sum((x / largest) ** 100) ** 0.01
