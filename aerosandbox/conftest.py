"""Settings for all tests of AeroSandbox."""

import os
import sys

import pytest

# Drawings must not open windows, which wait until somebody closes them. These variables also reach the processes that
# tests start. They have to be set before Matplotlib, PyVista and Plotly are imported.
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYVISTA_OFF_SCREEN"] = "true"
os.environ["PLOTLY_RENDERER"] = "json"

# With `pytest -n`, each process gets one core.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def pytest_configure(config):
    config.addinivalue_line(
        "filterwarnings", "ignore:FigureCanvasAgg is non-interactive"
    )


@pytest.fixture(autouse=True)
def close_figures():
    """Close the figures of each test, which would otherwise stay in memory until the end."""
    yield
    if "matplotlib.pyplot" in sys.modules:
        sys.modules["matplotlib.pyplot"].close("all")
