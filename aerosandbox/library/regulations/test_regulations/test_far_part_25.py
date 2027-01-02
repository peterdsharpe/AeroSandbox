import pytest

import aerosandbox.numpy as np
from aerosandbox.library.regulations.far_part_25 import limit_load_factors
from aerosandbox.tools import units as u


@pytest.mark.parametrize(
    "weight_lb, expected",
    [
        (2000, 3.8),  # 2.1 + 24 / 12 is above the cap of 3.8
        (20000, 2.9),  # 2.1 + 24 / 30
        (40000, 2.58),  # 2.1 + 24 / 50
        (175000, 2.5),  # 2.1 + 24 / 185 is below the floor of 2.5
        (987000, 2.5),
    ],
)
def test_limit_load_factors_match_regulation(weight_lb, expected):
    """14 CFR 25.337(b) and (c), with weights in pounds."""
    positive, negative = limit_load_factors(weight_lb * u.lbm)
    assert positive == pytest.approx(expected, abs=0.001)
    assert negative == -1


def test_limit_load_factors_of_a_batch():
    """Both load factors have the shape of the batch of masses (the negative one was a number)."""
    positive, negative = limit_load_factors(np.array([5000.0, 79000.0]))
    assert positive == pytest.approx([3.2416, 2.5], abs=1e-4)
    assert np.shape(negative) == (2,) and np.all(negative == -1)


if __name__ == "__main__":
    pytest.main([__file__])
