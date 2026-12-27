import signal
import time
import warnings

import numpy as onp
import pytest

from aerosandbox._version5 import AeroSandboxFutureWarning

with warnings.catch_warnings():  # That this module is gone in AeroSandbox 5.0
    warnings.simplefilter("ignore", AeroSandboxFutureWarning)
    from aerosandbox.visualization.carpet_plot_utils import (
        patch_nans,
        remove_nans,
        time_limit,
    )

needs_sigalrm = pytest.mark.skipif(
    not hasattr(signal, "SIGALRM"),
    reason="signal.SIGALRM is only available on POSIX systems.",
)


@needs_sigalrm
def test_time_limit():
    """It takes fractions of a second, and gives the signal back to whoever used it before."""

    def previous_handler(signum, frame):
        pass  # pragma: no cover

    old_handler = signal.signal(signal.SIGALRM, previous_handler)
    try:
        with time_limit(10):
            pass
        assert signal.getsignal(signal.SIGALRM) is previous_handler
        with pytest.raises(TimeoutError), time_limit(0.05):
            time.sleep(5)
        assert signal.getsignal(signal.SIGALRM) is previous_handler
        assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
    finally:
        signal.signal(signal.SIGALRM, old_handler)


def test_remove_nans():
    assert list(remove_nans(onp.array([1, onp.nan, 3]))) == [1, 3]


def test_patch_nans_simple_hole(capsys):
    """The other values stay, and so does the array of the caller."""
    x, y = onp.meshgrid(onp.arange(5.0), onp.arange(6.0))
    array = x + 10 * y
    array[2, 2] = onp.nan
    original = array.copy()

    patched = patch_nans(array, verbose=False)
    assert capsys.readouterr().out == ""
    assert patched == pytest.approx(x + 10 * y)
    onp.testing.assert_array_equal(array, original)

    patch_nans(array)
    assert "Bridging" in capsys.readouterr().out


def test_patch_nans_bridging_prefers_first_valid_pair():
    """
    In the bridging stage, candidate neighbor-pairs are listed in priority
    order (orthogonal pairs before diagonal ones), and the first valid pair
    should win. A dead-code `continue` used to let the *last* valid
    (diagonal) pair overwrite the intended value.

    This uses an 'hourglass' of two NaN blobs joined at a pinch cell whose
    horizontal neighbor-pair average (0.0) differs strongly from its
    diagonal pair average (200.0); the wrong bridged value measurably leaks
    through the later diffusion stage. The expected value below was
    computed with the corrected implementation; the pre-fix implementation
    gives 1.2869 at the probed cell.
    """
    blob_h, blob_w = 16, 12
    r, c = blob_h + 2, blob_w + 2  # The pinch cell
    array = onp.zeros((2 * blob_h + 5, blob_w + c + 3))
    array[r - 1, c - 1] = 200.0
    array[r + 1, c + 1] = 200.0
    array[r - blob_h : r, c : c + blob_w] = onp.nan  # Upper blob
    array[r + 1 : r + 1 + blob_h, c - blob_w + 1 : c + 1] = onp.nan  # Lower blob
    array[r, c] = onp.nan  # The pinch cell joining the blobs

    patched = patch_nans(array, verbose=False)

    assert not onp.any(onp.isnan(patched))
    assert patched[25, 8] == pytest.approx(1.1573949105, abs=0.04)


@pytest.mark.parametrize(
    "edge", [onp.s_[:, 0], onp.s_[:, -1], onp.s_[0, :], onp.s_[-1, :]]
)
def test_patch_nans_treats_all_edges_alike(edge):
    """
    The right edge used to be patched with values from the left edge, 6 steps off. All four edges are
    1.6 steps off in the corner, where the slope of the plane is lost.
    """
    x, y = onp.meshgrid(onp.linspace(0, 1, 12), onp.linspace(0, 1, 12))
    truth = 3 * x + 3 * y
    array = truth.copy()
    array[edge] = onp.nan
    step = 3 / 11  # From a point to its neighbor

    patched = patch_nans(array, verbose=False)
    assert patched == pytest.approx(truth, abs=2 * step)
