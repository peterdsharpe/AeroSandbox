import subprocess
import sys

import casadi as cas
import numpy as np
import pytest

pytest.importorskip("plotly")

import plotly.graph_objects as go

from aerosandbox.visualization.plotly import plot_point_cloud, spy


@pytest.fixture
def shown(monkeypatch):
    """The figures that would have been shown"""
    figures = []
    monkeypatch.setattr(go.Figure, "show", lambda self: figures.append(self))
    return figures


def test_spy(shown):
    """It shows where the matrix is not zero, and used to change the matrix, too."""
    matrix = np.array([[1.0, 0.0, 100.0], [0.0, -5.0, 0.0]])
    original = matrix.copy()

    figures = [spy(matrix, show=False), spy(cas.sparsify(cas.DM(matrix)))]
    assert shown == figures[1:]
    np.testing.assert_array_equal(matrix, original)
    for figure in figures:
        points = set(zip(figure.data[0].y.tolist(), figure.data[0].x.tolist()))
        assert points == {(0, 0), (0, 2), (1, 1)}


def test_plot_point_cloud(shown):
    points = np.arange(12).reshape(4, 3)
    plot_point_cloud(points)
    data = shown[0].data[0]
    np.testing.assert_array_equal(np.stack([data.x, data.y, data.z], axis=1), points)


def test_import_does_not_change_the_default_renderer():
    """Setting it to "browser" made all later figures in a notebook open in browser tabs."""
    code = (
        "import plotly.io as pio; pio.renderers.default = 'json'; "
        "import aerosandbox.visualization.plotly; assert pio.renderers.default == 'json'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
