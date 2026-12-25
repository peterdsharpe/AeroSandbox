import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

NUMBERS = [
    5,
    5.0,
    onp.float64(5),
    onp.array([1, 2, 3]),
    [onp.array(5), onp.array(7)],
    {"a": (1, "text", None)},
    [[1] * 10] * 10,
]


@pytest.mark.parametrize("x", NUMBERS)
def test_numbers(x):
    assert np.library_of(x) is None
    assert not np.is_symbolic(x)
    assert np.get_value(x) is x


def test_unknowns():
    x = asb.Opti().variable(init_guess=[1, 2, 3])
    for y in (x, [1, x], (x, x), {"a": [[1], [x[0]]]}, cas.MX(3), [1.0, cas.MX(3)]):
        assert np.library_of(y) == "unsolved"
        assert np.is_symbolic(y)
    assert np.get_value(2 * x) == pytest.approx([2, 4, 6])


def test_pytorch():
    torch = pytest.importorskip("torch")
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    for y in (x, [1, x], {"a": [[1], [x[0]]]}, torch.nn.Parameter(x)):
        assert np.library_of(y) == "torch"
        assert not np.is_symbolic(y)
    assert np.get_value(x) == pytest.approx([1, 2])

    @torch.vmap
    def f(x):
        assert np.is_symbolic(x)
        return x

    f(x)


if __name__ == "__main__":
    pytest.main([__file__])
