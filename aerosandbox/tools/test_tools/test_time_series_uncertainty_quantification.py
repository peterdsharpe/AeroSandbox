import numpy as np
import pytest

import aerosandbox.tools.statistics.time_series_uncertainty_quantification as tsuq
from aerosandbox.tools.statistics.time_series_uncertainty_quantification import (
    bootstrap_fits,
    estimate_noise_standard_deviation,
)


def test_estimate_noise_standard_deviation():
    rng = np.random.default_rng(0)
    signal = 5 + np.sin(np.linspace(0, 6, 3000))
    data = signal + 0.1 * rng.normal(size=3000)
    for order in (1, 5, None):
        assert estimate_noise_standard_deviation(data, order) == pytest.approx(
            0.1, rel=0.04
        )

    ### By hand: the differences of order n of white noise have `(2 n)! / n!**2` times its variance.
    data = rng.normal(size=9)
    for order, factor in {1: 2, 2: 6, 3: 20}.items():
        expected = np.mean(np.diff(data, n=order) ** 2 / factor) ** 0.5
        assert estimate_noise_standard_deviation(data, order) == pytest.approx(expected)

    with pytest.raises(ValueError, match="at least 2"):
        estimate_noise_standard_deviation(np.array([1.0]))


@pytest.fixture(scope="module")
def dataset():
    """A noisy sine wave, in units for which neither range is near 1."""
    rng = np.random.default_rng(0)
    x = rng.uniform(100, 700, size=400)
    y = 50 * np.sin(x / 100)
    return x, y, y + 2 * rng.normal(size=400)


def test_bootstrap_fits(dataset):
    """The fits scatter around the true curve, by much less than the noise."""
    x, _, y = dataset
    np.random.seed(0)
    x_fit, fits = bootstrap_fits(x, y, y_noise_stdev=2, n_bootstraps=20, fit_points=30)
    assert x_fit == pytest.approx(np.linspace(np.min(x), np.max(x), 30))
    assert fits.shape == (20, 30)

    errors = fits - 50 * np.sin(x_fit / 100)
    assert np.max(np.abs(np.mean(errors, axis=0)[1:-1])) < 1.2
    scatter = np.std(fits, axis=0)[1:-1]
    assert np.all(scatter > 0.05) and np.all(scatter < 1.2)


def test_bootstrap_fits_do_not_depend_on_units_or_order(dataset):
    x, _, y = dataset

    def fit(x, y, **kwargs):
        np.random.seed(0)
        return bootstrap_fits(x, y, n_bootstraps=3, **kwargs)[1]

    points = np.array([150.0, 400, 650])
    expected = fit(x, y, y_noise_stdev=2, fit_points=points)
    order = np.argsort(x)
    for result in (
        fit(x, y, y_noise_stdev=2, fit_points=points, normalize=False),
        fit(x / 1e3, y, y_noise_stdev=2, fit_points=points / 1e3),
        fit(x, y / 1e3 - 7, y_noise_stdev=2 / 1e3, fit_points=points) * 1e3 + 7e3,
        fit(x[order], y[order], y_noise_stdev=2, fit_points=points),
        fit(
            np.append(x, [1, np.nan]),
            np.append(y, [np.nan, 1]),
            y_noise_stdev=2,
            fit_points=points,
        ),
    ):
        assert result == pytest.approx(expected, rel=1e-4)


def test_bootstrap_fits_as_splines(dataset, capsys):
    """If the noise is not given, it is estimated from the data, in the order in which they come."""
    x, y_true, _ = dataset
    x, y = np.sort(x), y_true[np.argsort(x)]
    y = y + 2 * np.random.default_rng(1).normal(size=len(x))
    np.random.seed(0)
    splines = bootstrap_fits(x, y, x_noise_stdev=1, n_bootstraps=3, fit_points=None)
    assert "noise standard deviation" in capsys.readouterr().out
    assert len(splines) == 3
    for spline in splines:
        assert spline(400) == pytest.approx(50 * np.sin(4), abs=2)


def test_bootstrap_fits_raises_instead_of_hanging_on_persistent_nan(monkeypatch):
    """
    If every spline fit evaluates to NaN, bootstrap_fits should raise a clear
    ValueError instead of looping forever.
    """

    class NaNSpline:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, x):
            return np.nan

    monkeypatch.setattr(tsuq, "Spline", NaNSpline)
    x = np.linspace(0, 1, 20)
    with pytest.raises(ValueError, match="non-NaN"):
        bootstrap_fits(x, x**2, y_noise_stdev=0.1, n_bootstraps=5)
