import aerosandbox as asb
import aerosandbox.numpy as np
import casadi as cas
import numpy as onp
import pytest
import scipy


def test_softmax_limits():
    """More hardness brings it closer to the maximum, and it does not overflow."""
    assert np.softmax(0, 0, hardness=1) == pytest.approx(np.log(2))
    assert np.softmax(1000, 1001, 999, hardness=20) == pytest.approx(1001)
    assert np.softmin(1000, 1001, 999, hardness=20) == pytest.approx(999)
    x = np.linspace(-1000, 1000, 5)
    assert np.softmax(x, 0) == pytest.approx([0, 0, np.log(2), 500, 1000])
    assert np.softplus(x) == pytest.approx([0, 0, np.log(2), 500, 1000])
    assert np.softplus(cas.DM(x)) == pytest.approx(np.softplus(x))

    with pytest.raises(ValueError, match="exactly one"):
        np.softmax(1, 2, hardness=1, softness=1)
    with pytest.raises(ValueError, match="positive"):
        np.softmax(1, 2, softness=0)
    with pytest.raises(ValueError, match="two or more"):
        np.softmax(1)
    with pytest.raises(ValueError, match="exactly one"):
        np.softmax_scalefree(1, 2, relative_softness=1, relative_hardness=1)
    assert np.softmin_scalefree(1, 2, relative_hardness=9) == np.softmin_scalefree(
        1, 2, relative_softness=1 / 9
    )
    # The error names what was given: a hardness of 0 divided by zero, and a negative one was called a softness
    for kwargs in ({"hardness": 0}, {"hardness": -1}):
        with pytest.raises(ValueError, match="`hardness` must be positive"):
            np.softmax(1, 2, **kwargs)
    with pytest.raises(ValueError, match="`relative_hardness` must be positive"):
        np.softmax_scalefree(1, 2, relative_hardness=-1)
    with pytest.warns(DeprecationWarning, match="`threshold` has no effect"):
        assert np.softplus(x, threshold=0) == pytest.approx(np.softplus(x))
    # `softplus()` and `swish()` name their sharpness as `softmax()` does; `beta`, by position too, is the old `hardness`
    with pytest.warns(DeprecationWarning, match="`beta` is now `hardness`"):
        assert np.softplus(x, 3) == pytest.approx(np.softplus(x, hardness=3))
    assert np.softplus(x, hardness=3) == pytest.approx(np.softplus(x, softness=1 / 3))
    with pytest.warns(DeprecationWarning, match="`beta` is now `hardness`"):
        assert np.swish(x, beta=3) == pytest.approx(np.swish(x, softness=1 / 3))
    with pytest.raises(ValueError, match="`hardness` must be positive"):
        np.swish(x, hardness=0)

    # What `np.max()` gives for infinite values (they were NaN), and NaN stays NaN; lists, as in `softmin()`
    with onp.errstate(invalid="ignore"):
        assert [np.softmax(np.inf, 1.0), np.softmax(-np.inf, -np.inf), np.softmax(np.array([np.inf, 1.0]), axis=0)] == [
            np.inf, -np.inf, np.inf
        ]
    assert np.isnan(np.softmax(np.nan, 1.0)) and np.isnan(np.softmax(np.inf, np.nan))
    assert np.softmin_scalefree([1.0, 2.0], [3.0, 0.0]) == pytest.approx(np.softmin_scalefree(np.array([1.0, 2.0]), np.array([3.0, 0.0])))


@pytest.mark.parametrize("library", ["numbers", "opti", "torch", "jax"])
def test_softmax_along_an_axis(library, request):
    """
    One array, reduced as by `np.max()`: the values of the element-wise form, exact first and second derivatives, and no
    NaN where terms are far below exp(-700).
    """
    from aerosandbox.numpy._dispatch import gradient_of, jacobian_of

    x = onp.array([[0.3, 0.9, 0.5], [0.0, -70.0, -140.0]])
    weights = onp.array([1.0, 2.0])
    if library == "torch":
        x = pytest.importorskip("torch").tensor(x)
    elif library == "jax":
        jax = pytest.importorskip("jax")
        request.getfixturevalue("jax_with_double_precision")
        x = jax.numpy.asarray(x)
    like = asb.Opti().variable(onp.zeros(2)) if library == "opti" else None

    def f(x):
        return np.sum(np.softmax(x, softness=0.1, axis=1) * weights)

    p = scipy.special.softmax(onp.asarray(x) / 0.1, axis=1)
    expected = 0.1 * scipy.special.logsumexp(onp.asarray(x) / 0.1, axis=1)
    assert np.get_value(np.softmax(x, softness=0.1, axis=1)) == pytest.approx(
        expected, rel=1e-15, abs=1e-15
    )
    assert np.get_value(np.softmax(*x.T, softness=0.1)) == pytest.approx(
        expected, rel=1e-15, abs=1e-15
    )
    assert np.get_value(jacobian_of(f, x, like=like)) == pytest.approx(
        weights[:, None] * p, rel=1e-14, abs=1e-300
    )
    if library != "numbers":  # Numbers carry first derivatives only
        hessian = np.get_value(
            jacobian_of(lambda v: gradient_of(f, v), x, like=like)
        ).reshape(6, 6)
        blocks = [w / 0.1 * (onp.diag(q) - onp.outer(q, q)) for w, q in zip(weights, p)]
        assert hessian == pytest.approx(
            scipy.linalg.block_diag(*blocks), rel=1e-13, abs=1e-300
        )
        assert not onp.isnan(hessian).any()


def test_softmax_axes_and_shapes():
    """`axis` is that of `np.max()`: None means all entries. `softmin()` takes it too."""
    from aerosandbox.numpy import _dual

    x = onp.random.default_rng(0).uniform(size=(2, 3, 4))
    arrays = [x, asb.Opti().variable(init_guess=x), _dual.make(x, x[None])]
    torch = pytest.importorskip("torch")
    for axis in (None, 0, -1, (0, 2)):
        expected = 0.1 * scipy.special.logsumexp(x / 0.1, axis=axis)
        for y in [*arrays, torch.tensor(x)]:
            result = np.softmax(y, softness=0.1, axis=axis)
            assert np.shape(result) == np.shape(expected)
            assert np.get_value(result) == pytest.approx(expected, rel=1e-14)
            assert np.get_value(np.softmin(y, hardness=10, axis=axis)) == (
                pytest.approx(-0.1 * scipy.special.logsumexp(-x / 0.1, axis=axis))
            )
    with pytest.raises(ValueError, match="one array"):
        np.softmax(x, x, axis=0)


def test_sigmoid_types():
    """All documented sigmoid_type options should be accepted (regression
    test: 'logistic' used to raise ValueError due to `== ("tanh" or
    "logistic")`)."""
    for sigmoid_type in ["tanh", "arctan", "polynomial"]:
        assert np.sigmoid(0, sigmoid_type=sigmoid_type) == pytest.approx(0.5)
        assert np.sigmoid(1e9, sigmoid_type=sigmoid_type) == pytest.approx(1, abs=1e-6)
        assert np.sigmoid(-1e9, sigmoid_type=sigmoid_type) == pytest.approx(0, abs=1e-6)

    # "logistic" is a deprecated name of "tanh", the same curve: 1 / (1 + exp(-2x)), not the logistic function of x
    x = np.linspace(-3, 3, 7)
    with pytest.warns(DeprecationWarning, match="now \"tanh\""):
        assert np.sigmoid(x, sigmoid_type="logistic") == pytest.approx(np.sigmoid(x, sigmoid_type="tanh"))
    assert np.sigmoid(x) == pytest.approx(1 / (1 + np.exp(-2 * x)))

    assert np.sigmoid(np.array([-99, 0, 99]), normalization_range=(2, 6)) == (
        pytest.approx([2, 4, 6])
    )

    with pytest.raises(ValueError, match="polynomial"):
        np.sigmoid(0, sigmoid_type="not_a_real_sigmoid")  # ty: ignore[invalid-argument-type]  # On purpose


def test_softmax_scalefree_is_elementwise():
    """The softness of an element used to depend on all the other elements."""
    a = np.array([1.0, 100.0])
    b = np.array([1.01, 100.0])
    assert np.softmax_scalefree(a, b)[0] == pytest.approx(
        np.softmax_scalefree(1.0, 1.01)
    )
    assert np.softmax_scalefree(a, 0.5)[0] == pytest.approx(
        np.softmax_scalefree(1.0, 0.5)
    )


def test_softmax_scalefree_at_zero():
    assert np.softmax_scalefree(0.0, 0.0) == pytest.approx(0, abs=1e-15)

    x = cas.MX.sym("x")
    gradient = cas.gradient(np.softmax_scalefree(x, 0.0), x)
    assert float(cas.Function("f", [x], [gradient])(0)) == pytest.approx(0.5)


def test_swish_gradient_far_from_zero():
    """The gradient used to be NaN below about -709."""
    x = cas.MX.sym("x")
    gradient = cas.Function("f", [x], [cas.gradient(np.swish(x), x)])
    assert float(gradient(-1000)) == pytest.approx(0)
    assert float(gradient(1000)) == pytest.approx(1)
