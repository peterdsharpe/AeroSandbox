"""What JAX needs so that NumPy's calls work on its arrays: it does not take lists, except to join them."""

import operator

import jax
import jax.numpy as jnp
import numpy as np

from aerosandbox.numpy._dispatch import factorize, library_of

_TAKES_LISTS = {
    "array", "asarray", "stack", "concatenate", "hstack", "vstack", "dstack", "column_stack", "einsum",
}  # fmt: skip

stop_derivatives = jax.lax.stop_gradient


def _without_derivatives(x):
    # `jax.grad()` and `jax.jvp()` know the values, unlike `jax.jit()`
    while hasattr(x, "primal"):
        x = x.primal
    return x


def is_symbolic(x) -> bool:
    return isinstance(_without_derivatives(x), jax.core.Tracer)


def get_value(x) -> np.ndarray:
    return (
        np.full(x.shape, np.nan)
        if is_symbolic(x)
        else np.asarray(_without_derivatives(x))
    )


def needs_derivatives(x) -> bool:
    return isinstance(x, jax.core.Tracer)


def change_precision(x, dtype=None):
    is_float = jnp.issubdtype(x.dtype, jnp.floating)
    return x.astype(dtype or jnp.result_type(float)) if is_float else x


def adopt(x):
    return x


def gradient(f, x: jax.Array) -> jax.Array:
    return jax.grad(f)(x)


vectorize = jax.vmap


def convert_like(x, like) -> jax.Array:
    dtype = jnp.result_type(*[i for i in jax.tree.leaves(like) if library_of(i)])
    is_float = jnp.issubdtype(dtype, jnp.floating)
    return jnp.asarray(x, dtype if is_float else float)


def solve_sparse(rows, columns, entries, b: jax.Array) -> jax.Array:
    def multiply(x):
        return jnp.zeros_like(x).at[rows].add(entries * x[columns])

    def solve_with(trans: str):
        def solve(entries, b):
            if not np.any(
                b
            ):  # So that an error comes only if somebody needs derivatives
                return np.asarray(b)
            x = factorize(rows, columns, entries).solve(np.asarray(b, float), trans)
            return x.astype(b.dtype)

        return lambda _, b: jax.pure_callback(
            solve, b, entries, b, vmap_method="sequential"
        )

    return jax.lax.custom_linear_solve(multiply, b, solve_with("N"), solve_with("T"))


def call_later(f, shapes: tuple, inputs: list) -> tuple:
    dtype = jnp.result_type(float)
    return jax.pure_callback(
        lambda *values: tuple(
            np.asarray(i, dtype) for i in f(*[np.asarray(v, float) for v in values])
        ),
        tuple(jax.ShapeDtypeStruct(shape, dtype) for shape in shapes),
        *map(jax.lax.stop_gradient, inputs),
        vmap_method="sequential",
    )


def _array(x):
    if isinstance(x, (list, tuple)) and library_of(x):
        x = [
            np.asarray(i)
            if isinstance(i, (list, tuple)) and not library_of(i)
            else _array(i)
            for i in x
        ]
        return jnp.stack(jnp.broadcast_arrays(*x))
    return x


def call(path: str, *args, **kwargs):
    if path == "asanyarray":
        path = "asarray"
    if path in ("array", "asarray") or path not in _TAKES_LISTS:
        args = [_array(x) for x in args]
    elif isinstance(args[0], (list, tuple)):
        args = (
            [x if library_of(x) else np.asarray(x) for x in map(_array, args[0])],
            *args[1:],
        )
    if path.endswith("_like"):
        kwargs = {k: v for k, v in kwargs.items() if k in ("dtype", "shape")}
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    if path == "put_item":
        x, new, i = args
        return jnp.asarray(x).at[i].set(new)
    return operator.attrgetter(path)(jnp)(*args, **kwargs)
