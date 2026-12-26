"""Settings for testing the tutorials: `pytest tutorial --nbval-lax`."""

import os

# Drawings must not open windows, and each process gets one core.
os.environ["PYVISTA_OFF_SCREEN"] = "true"
os.environ["PLOTLY_RENDERER"] = "json"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")


def pytest_configure(config):
    # In parallel runs, all cells of a notebook go to the same process, since they need each other.
    if config.getoption("dist", "no") != "no":
        config.option.dist = "loadfile"
