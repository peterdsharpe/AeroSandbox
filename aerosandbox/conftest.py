"""Settings for all tests of AeroSandbox."""

import contextlib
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


@contextlib.contextmanager
def jax_in_double_precision():
    """
    JAX, in double precision within the block. Tests switch it only so, not with `jax.config.update("jax_enable_x64")`
    or `jax.enable_x64()`:
    - the setting is global, so a test that left it on would change others; `with jax.enable_x64(True)` is not always
      enough, either: JAX runs an `Opti` solver in another thread, which does not see that;
    - JAX's caches are cleared when the setting goes back: JAX 0.12 keeps, from a `jax.jit()` traced in double
      precision, the 64-bit integers of a NumPy index array such as NeuralFoil's `flip_features()` indices, and a later
      single-precision `x[..., indices]` of the same function then fails ("lax.add requires arguments to have the same
      dtypes").
    """
    jax = pytest.importorskip("jax")
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield jax
    finally:
        jax.config.update("jax_enable_x64", before)
        if not before:
            jax.clear_caches()


@pytest.fixture
def jax_with_double_precision():
    """JAX, in double precision until the test ends (see `jax_in_double_precision()`)."""
    with jax_in_double_precision() as jax:
        yield jax


@pytest.fixture(params=["numpy", "Opti", "torch", "jax"])
def in_library(request):
    """
    A function `in_library(f, x)` that returns `f(x)` for a NumPy array `x`, computed in one library, in double
    precision, as a NumPy array. In an `Opti`, `x` is a parameter, and the problem is solved if `f` adds unknowns, as an
    implicit analysis does. JAX runs `jax.jit(f)`.
    """
    import numpy as onp

    library = request.param
    if library == "torch":
        torch = pytest.importorskip("torch")
        return lambda f, x: f(torch.tensor(x, dtype=torch.float64)).detach().numpy()
    if library == "jax":
        jax = request.getfixturevalue("jax_with_double_precision")
        return lambda f, x: onp.asarray(jax.jit(f)(jax.numpy.asarray(x)))
    if library == "Opti":
        import aerosandbox as asb

        def in_opti(f, x):
            opti = asb.Opti()
            y = f(opti.parameter(x))
            return onp.asarray(
                opti.solve(verbose=False)(y) if opti.nx > 0 else opti.value(y), float
            )

        return in_opti
    return lambda f, x: onp.asarray(f(onp.asarray(x, float)), float)
