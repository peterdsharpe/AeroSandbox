import aerosandbox.numpy as np
from aerosandbox.common import are_known_to_be_equal


def softmax_scalefree(x: np.ndarray, counts: list | None = None) -> float:
    """
    Compute a smooth maximum of the elements of `x`, with an automatically-chosen smoothing scale.

    The smoothing scale ("softness") is chosen automatically as 1% of the largest element (with a
    floor of 1e-6 on that largest element).

    Note: this is intentionally NOT the same function as `aerosandbox.numpy.softmax_scalefree`,
    despite the shared name. That function takes `*args` and scales its softness by the L2 norm of
    the inputs; this one takes a single vector and scales by the maximum element. The two give
    (slightly) different numerical results, so they cannot be interchanged without changing
    AeroBuildup outputs.

    Parameters
    ----------
    x : np.ndarray
        A vector of values to take the smooth maximum of.

    counts : list, optional
        How much each element counts, 1 by default: an element that counts 1/2 twice is the same as that element once
        (the two halves of a wing drawn as two, `WingStrips.counts`).

    Returns
    -------
    float
        The smooth maximum of the values in `x`.
    """
    if len(x) == 1:
        return x[0]
    weighted = counts is not None and not all(are_known_to_be_equal(c, 1.0) for c in counts)
    # 1% of the root mean square: smooth in x, also where the largest values tie (every round fuselage, whose width and
    # height are equal), which 1% of the largest is not; and equal to that where all tie
    softness = 0.01 * (np.mean(x**2) + 1e-12) ** 0.5
    x = x / softness
    largest = np.max(x)
    # Far below the largest one, the exponent is limited, so that nothing underflows
    exponents = np.maximum(x - largest, -500)
    if weighted:
        terms = np.exp(exponents)
        return softness * (largest + np.log(sum(c * terms[k] for k, c in enumerate(counts))))
    return softness * (largest + np.log(np.sum(np.exp(exponents))))
