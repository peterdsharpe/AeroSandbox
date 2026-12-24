import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("plotly")

from aerosandbox.visualization.plotly import spy


def test_spy_does_not_change_the_matrix():
    matrix = np.array([[1.0, 0.0, 100.0], [0.0, -5.0, 0.0]])
    original = matrix.copy()

    fig = spy(matrix, show=False)

    np.testing.assert_array_equal(matrix, original)
    points = set(zip(fig.data[0].y.tolist(), fig.data[0].x.tolist()))
    assert points == {(0, 0), (0, 2), (1, 1)}


def test_import_does_not_change_the_default_renderer():
    """Setting it to "browser" made all later figures in a notebook open in browser tabs."""
    code = (
        "import plotly.io as pio; pio.renderers.default = 'json'; "
        "import aerosandbox.visualization.plotly; assert pio.renderers.default == 'json'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    pytest.main([__file__])
