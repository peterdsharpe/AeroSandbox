"""What JAX needs so that NumPy's calls work on its arrays: it does not take lists, except to join them."""

import operator
from collections.abc import Callable
from typing import Any

import jax
import jax.core
import jax.numpy as jnp
import numpy as np

from aerosandbox.numpy._dispatch import (
    differ,
    factorize,
    is_at_reference,
    library_of,
    split_aux,
)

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
    # At the reference of `hold_at()`, as traced, so that its run takes the trace's path
    return isinstance(_without_derivatives(x), jax.core.Tracer) or is_at_reference()


def value_to_hold(x) -> np.ndarray:
    """
    The value of `x` for `hold()`, also at the reference of `hold_at()`. In a batch of `jax.vmap()`, it is that of all cases
    if they have the same. NaN if they differ, or where JAX traces it.
    """
    x = _without_derivatives(x)
    if not isinstance(x, jax.core.Tracer):
        return np.asarray(x)
    cases = read_cases(x)
    return np.full(np.shape(x), np.nan) if cases is None or differ(cases) else cases[0]


def get_value(x) -> np.ndarray:
    return (
        np.full(x.shape, np.nan)
        if is_symbolic(x)
        else np.asarray(_without_derivatives(x))
    )


def get_cases(x) -> np.ndarray | None:
    """Return the values of all cases of the batches of `jax.vmap()`, along the first axis. `jax.jit()` knows none."""
    return None if is_at_reference() else read_cases(x)


def read_cases(x) -> np.ndarray | None:
    x = _without_derivatives(x)
    if hasattr(x, "batch_dim"):
        cases = read_cases(x.val)
        if cases is None or x.batch_dim is None:
            return cases
        return np.moveaxis(cases, x.batch_dim + 1, 1).reshape(-1, *x.shape)
    return None if isinstance(x, jax.core.Tracer) else np.asarray(x)[None]


leaves = jax.tree.leaves


def run_at_reference(f: Callable, reference: tuple, args: tuple) -> None:
    """Run `f` at the arguments `reference`, of the types of `args`, with values: for its choices, see `hold_at()`."""
    with jax.ensure_compile_time_eval():  # Not into the trace
        f(*jax.tree.map(lambda r, x: jnp.asarray(r, dtype=getattr(x, "dtype", None)), reference, args))


def needs_derivatives(x) -> bool:
    return isinstance(x, jax.core.Tracer) or is_at_reference()


def change_precision(x, dtype=None):
    is_float = jnp.issubdtype(x.dtype, jnp.floating)
    return x.astype(dtype or jnp.result_type(float)) if is_float else x


def adopt(x):
    return x


def gradient(f, x: jax.Array) -> jax.Array:
    return jax.grad(f)(x)


def jacobian(f, x: jax.Array, has_aux: bool = False):
    if not has_aux:
        return jax.jacfwd(f)(x)
    split, join = split_aux(f, jax.tree.flatten, jax.tree.unflatten)
    jacobian, arrays = jax.jacfwd(split, has_aux=True)(x)
    return jacobian, join(arrays)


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


def scan(f: Callable, init: Any, xs: Any, length: int | None) -> tuple[Any, Any]:
    """`_dispatch.scan()` with arrays of JAX: `jax.lax.scan()`, with `xs` stacked, and a carry of the kinds it keeps."""
    is_tuple = isinstance(xs, tuple)
    if xs is not None:
        like = (init, xs)
        xs = tuple(
            (jnp.stack(x) if isinstance(x, list) else x) if library_of(x) else convert_like(np.asarray(x), like)
            for x in (xs if is_tuple else (xs,))
        )
        if not is_tuple:
            xs = xs[0]
    first = None if xs is None else jax.tree.map(operator.itemgetter(0), xs)
    def kinds(tree):
        return jax.tree.map(lambda x: (getattr(x, "shape", ()), getattr(x, "dtype", None) or jnp.result_type(x)), tree)

    for _ in range(8):  # Until the carry keeps its shapes and types, as after `b = [0, 2]` and two steps
        shapes = jax.eval_shape(f, init, first)[0]
        if kinds(init) == kinds(shapes):
            break
        init = jax.tree.map(lambda x, s: jnp.broadcast_to(jnp.asarray(x, s.dtype), s.shape), init, shapes)
    return jax.lax.scan(f, init, xs, length)


def _array(x):
    """Turn a list into an array, as NumPy does. Tuples stay if they contain only numbers: they are shapes or axes."""
    if isinstance(x, (list, tuple)) and library_of(x):
        return jnp.stack(jnp.broadcast_arrays(*map(_array, x)))
    return np.asarray(x) if isinstance(x, list) else x


def call(path: str, *args, **kwargs):
    if path == "asanyarray":
        path = "asarray"
    if path in ("block", "select", "linalg.multi_dot"):
        pass  # Their arguments stay lists
    elif path in ("array", "asarray") or path not in _TAKES_LISTS:
        args = [_array(x) for x in args]
        kwargs = {k: _array(v) for k, v in kwargs.items()}
    elif isinstance(args[0], (list, tuple)):
        args = (
            [x if library_of(x) else np.asarray(x) for x in map(_array, args[0])],
            *args[1:],
        )
    if path.endswith("_like"):  # JAX has only one memory order, and no subclasses
        kwargs = {k: v for k, v in kwargs.items() if k not in ("order", "subok")}
    if path == "clip":
        kwargs = {k.removeprefix("a_"): v for k, v in kwargs.items()}
    if path == "put_item":
        x, new, i = args
        return jnp.asarray(x).at[i].set(new)
    try:
        function = operator.attrgetter(path)(jnp)
    except AttributeError:
        raise NotImplementedError(
            f"JAX has no function `jax.numpy.{path}()`."
        ) from None
    return function(*args, **kwargs)


def _levels_with_values(x) -> int | None:
    """
    The number of levels of derivatives that JAX takes of `x` as it runs, as by `jax.grad()` or `jax.jvp()`, where it
    knows its values (outside of `jax.jit()`, `jax.checkpoint()` and `jax.lax.scan()`), or None where it doesn't.
    """
    levels = 0
    while isinstance(x, jax.core.Tracer):
        if hasattr(x, "primal"):  # Forward mode, which `jax.grad()` takes too
            levels, x = levels + 1, x.primal
        elif hasattr(x, "batch_dim"):  # `jax.vmap()`
            x = x.val
        else:
            return None
    return levels


def root(first, value, matrix, solve) -> jax.Array:
    """
    See `_dispatch.root()`. Where JAX knows the values, Newton steps with a fixed Jacobian, one for each level of
    derivatives that it takes now (it takes them all as the function runs), each of which makes one more order exact: the
    residual then runs with values, and may choose by them (`np.hold()`, `np.known_value()`), as the analysis does
    outside. Else, as under `jax.jit()`, `jax.lax.custom_root()`, whose derivatives are exact at each order.
    """
    get_residual, residual = first.get_residual, first.residual  # (See `_dispatch._FirstRun`)
    value = jax.lax.stop_gradient(value)
    matrix = None if matrix is None else jax.lax.stop_gradient(matrix)
    levels = _levels_with_values(residual)
    if levels is not None:
        x = value
        for level in range(levels):
            residual = residual if level == 0 else get_residual(x)
            x = x - solve(residual - jax.lax.stop_gradient(residual), matrix, False)
        return x

    def solve_linear(linearized, b):
        return jax.lax.custom_linear_solve(
            linearized, b, lambda _, b: solve(b, matrix, False), lambda _, b: solve(b, matrix, True)
        )

    return jax.lax.custom_root(get_residual, value, lambda f, guess: value, solve_linear)


def solver_of_sparse(rows, columns, entries, like):
    """`solve(b, matrix, transposed)` for `root()`, with a sparse matrix of numbers (which may be traced)."""
    return lambda b, matrix, transposed: solve_sparse(*((columns, rows) if transposed else (rows, columns)), entries, b)
