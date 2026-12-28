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
os.environ.setdefault("OMP_NUM_THREADS", "1")


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_auto_num_workers(config):
    """With `pytest -n auto`, run single files in one process, which starts faster."""
    if all(".py" in argument for argument in config.args):
        return 0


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


@pytest.fixture
def jax_with_double_precision():
    """
    JAX, in double precision until the test ends: its setting is global, so a test that left it on would change others.
    `with jax.enable_x64(True)` is not always enough: JAX runs an `Opti` solver in another thread, which does not see that.
    """
    jax = pytest.importorskip("jax")
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield jax
    jax.config.update("jax_enable_x64", before)
