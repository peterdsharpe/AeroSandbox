"""Settings for testing the tutorials with `pytest tutorial --nbval-lax`: drawings must not open windows."""

import os

os.environ["PYVISTA_OFF_SCREEN"] = "true"
os.environ["PLOTLY_RENDERER"] = "json"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
