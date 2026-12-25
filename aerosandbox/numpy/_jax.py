"""What JAX needs so that NumPy's calls work on its arrays: it does not take lists, except to join them."""

import operator

import jax
import jax.numpy as jnp
import numpy as np

from aerosandbox.numpy._dispatch import library_of

_TAKES_LISTS = {
    "array", "asarray", "stack", "concatenate", "hstack", "vstack", "dstack", "column_stack", "einsum",
}  # fmt: skip

stop_derivatives = jax.lax.stop_gradient


def is_symbolic(x) -> bool:
    return isinstance(x, jax.core.Tracer)


def get_value(x) -> np.ndarray:
    return np.full(x.shape, np.nan) if is_symbolic(x) else np.asarray(x)


def adopt(x):
    return x


def _array(x):
    if isinstance(x, (list, tuple)) and library_of(x):
        return jnp.stack(jnp.broadcast_arrays(*map(_array, x)))
    return x


def call(path: str, *args, **kwargs):
    if path == "asanyarray":
        path = "asarray"
    if path in ("array", "asarray") or path not in _TAKES_LISTS:
        args = [_array(x) for x in args]
    if path.endswith("_like"):
        kwargs = {k: v for k, v in kwargs.items() if k in ("dtype", "shape")}
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    return operator.attrgetter(path)(jnp)(*args, **kwargs)
