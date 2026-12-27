import aerosandbox.numpy as np


def softmax_scalefree(x: np.ndarray) -> float:
    """
    Compute a smooth maximum of the elements of `x`, with an automatically-chosen smoothing scale.

    The smoothing scale ("softness") is chosen automatically as 1% of the root mean square of the
    elements, which is smooth: 1% of the largest one would give the result a kink where another
    element becomes the largest. A tiny constant keeps it positive if all elements are zero.

    Note: this is intentionally NOT the same function as `aerosandbox.numpy.softmax_scalefree`,
    despite the shared name. That function takes `*args` and scales its softness by the L2 norm of
    the inputs; this one takes a single vector and scales by the maximum element. The two give
    (slightly) different numerical results, so they cannot be interchanged without changing
    AeroBuildup outputs.

    Parameters
    ----------
    x : np.ndarray
        A vector of values to take the smooth maximum of.

    Returns
    -------
    float
        The smooth maximum of the values in `x`.
    """
    if len(x) == 1:
        return x[0]
    softness = 0.01 * (np.mean(x**2) + 1e-12) ** 0.5
    x = x / softness
    # Shifted by the largest one, whose terms cancel exactly in the value and in its derivatives
    largest = np.max(x)
    # Far below the largest one, the exponent is limited, so that nothing underflows
    exponents = np.maximum(x - largest, -500)
    return softness * (largest + np.log(np.sum(np.exp(exponents))))
