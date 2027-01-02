"""PyTorch's functions with NumPy's names and arguments."""

import contextlib
import functools
import inspect
import operator
import sys
import threading
import weakref
from typing import Any, Callable, NoReturn

import numpy as np
import torch
import torch._functorch.pyfunctorch
import torch.overrides
from torch.utils import _pytree  # PyTorch has no public module for this yet

from aerosandbox.numpy._dispatch import (
    JOINS,
    _libraries,
    _width,
    differ,
    factorize,
    invalidate,
    is_at_reference,
    library_of,
    split_aux,
)
from aerosandbox.numpy._dispatch import is_symbolic as lacks_values
from aerosandbox.numpy._unsolved import COMPOSITES, LISTS, tree


# (PyTorch compares its version by its numbers. Builds of 2.16 before its release, such as NVIDIA's 2.16.0a0, count.)
if torch.__version__ < "2.16.0.dev0":
    raise ImportError(
        f"AeroSandbox needs PyTorch 2.16 or newer, but this is {torch.__version__}. Before 2.15, derivatives through the "
        "solution of linear equations can be wrong without an error, such as the gradient of a stability derivative "
        "(https://github.com/pytorch/pytorch/issues/192540), and `torch.compile()` of 2.15 stops at operators such as "
        "`x ** 2`. Run `pip install --upgrade torch`."
    )


class Array(torch.Tensor):
    """A tensor that also works together with NumPy arrays: they become tensors of its device and precision.

    A plain tensor raises an error for `ndarray * tensor`. Indexing follows NumPy's rules, also where PyTorch's differ, as
    for `x[0, :, [1, 2]]` or `x[::-1]`. Everything else stays as in `torch.Tensor`. This is what AeroSandbox gives back for
    tensors (the guide "Gradients with PyTorch and JAX" promises that), but the name of the class is not public:
    `x.as_subclass(torch.Tensor)` gives a plain tensor. It pickles as a plain tensor, so that `torch.load()` reads a
    file without AeroSandbox, also with `weights_only=True`.
    """

    # For masks and indices: the type of the floats that they were made from
    precision: torch.dtype | None = None
    # So that pandas defers to these operators in `series * x`, which take the series as a NumPy array (`_operator`)
    __pandas_priority__ = 5000

    def __divmod__(self, other):  # (PyTorch's tensors have no `divmod()`)
        return self // other, self % other

    def __rdivmod__(self, other):
        return other // self, other % self

    @classmethod
    def __torch_function__(cls, func, types, args: tuple = (), kwargs=None):
        # `torch.compile()` ignores the `__getitem__()`, `__setitem__()` and operators of a subclass of tensors (ours are
        # below) and runs PyTorch's, whose rules differ from NumPy's, as for `x[0, :, i]`; it sends them here, though (see
        # `_send_setitem_here()`). As Python calls them: those of an `Array` first, else the reflected operator of the
        # `Array` on the right, as in `t - x`, while a plain tensor `t` keeps PyTorch's rules in `t[i]`, `t @ x` and
        # `t += x`, which changes `t`. (With keywords, a method of PyTorch, such as `x.add(y, alpha=2)`.)
        if _compiling():
            _send_setitem_here()  # (For a way to `torch._dynamo` other than `torch.compile()`, see there)
            name = _method_under_compile(func)
            if name is not None and not kwargs:
                if isinstance(args[0], Array):
                    return getattr(cls, name)(*args)
                if name in _REFLECTED and len(args) == 2 and isinstance(args[1], Array):
                    return getattr(cls, _REFLECTED[name])(args[1], args[0])
            if func is torch.Tensor.numpy:
                return _to_numpy(args, kwargs)
        result = super().__torch_function__(func, types, args, kwargs or {})
        if type(result) is cls:
            with torch._C.DisableTorchFunctionSubclass():
                if not result.is_floating_point():
                    result.precision = _get_precision(_find(args))
        return result

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """NumPy calls this for `ndarray * tensor`."""
        if library_of(inputs) == "unsolved":
            return NotImplemented  # So NumPy asks the unknown of the `Opti`
        out = kwargs.pop("out", None)
        if out is not None:
            result = getattr(ufunc, method)(*inputs, **kwargs)
            invalidate(out[0], inputs)
            return result
        if method != "__call__":
            raise TypeError(f"np.{ufunc.__name__}.{method}() does not work on tensors.")
        return _call(ufunc, inputs, kwargs)

    def __array_function__(self, function, types, args, kwargs):
        """NumPy calls this for its other functions, such as those in the formulas of `_unsolved.py`."""
        if library_of([args, kwargs]) == "unsolved":
            return NotImplemented
        if _name_of(function) not in _FUNCTIONS and function not in COMPOSITES:
            # As without this method: NumPy converts tensors, unless they need derivatives
            return function._implementation(*args, **kwargs)
        return _call(function, args, kwargs)


def eagerly(function: Callable, *args, **kwargs):
    """
    `function(*args)`, which `torch.compile()` runs as it is, without tracing it or what it calls, also where it runs a
    function untraced, whose calls it would trace (this becomes `torch.compiler.disable()` of it in `_send_setitem_here()`).
    """
    return function(*args, **kwargs)


def _to_numpy(args, kwargs):
    """
    `x.numpy()` of an `Array` under `torch.compile()`, which runs this without compiling (`_send_setitem_here()`): it
    would trace its own call of it in `Array.__torch_function__()` again and again (`to_numpy_helper()` of
    `torch._dynamo`), for a function of NumPy that it computes itself.
    """
    with torch._C.DisableTorchFunctionSubclass():
        return torch.Tensor.numpy(*args, **(kwargs or {}))


# Now, as `_unsolved.py` does for its own: else `torch.compile()` adds them while it traces, and compiles again on the
# next call
_libraries[torch.Tensor] = _libraries[Array] = "torch"


def _wrap(result, args):
    """Turn the tensors in the result of an operation into `Array`. Its arguments give the precision of masks and indices."""
    if isinstance(result, (list, tuple)):
        return type(result)(_wrap(x, args) for x in result)
    if type(result) is torch.Tensor:
        result = result.as_subclass(Array)
    if type(result) is Array and not result.is_floating_point():
        result.precision = _get_precision(_find(args))
    return result


# True while `torch.compile` traces (it folds the call), so that `_apply()` leaves out what it cannot trace. Of PyTorch's
# checks, this one costs least in eager mode.
_compiling = torch.compiler.is_dynamo_compiling


def _is_captured(x: torch.Tensor) -> bool:
    """
    Whether a CUDA graph is being captured (`torch.cuda.graph()`), so that nobody can read the values of `x`. A replay
    repeats the same work on the card for other inputs, without Python: so, as while `jax.jit()` traces, no value may
    decide anything, and nothing may wait for the card.
    """
    # (`x.is_cuda` last: for an `Array`, PyTorch runs `__torch_function__()` for it, which takes longer than the others)
    return torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing() and x.is_cuda


# Small arrays of NumPy that formulas used on a GPU, by their contents: a copy to the card takes longer than most
# operations there, and a captured CUDA graph would repeat it at each replay. The oldest one goes first.
_constants: dict[tuple, torch.Tensor] = {}
_MAX_CONSTANTS, _MAX_BYTES_OF_A_CONSTANT = 2**11, 2**15
_CPU = torch.device("cpu")


def _constant(x: np.ndarray, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Return an array of NumPy as a tensor on a device, which others may use, too: nobody may write to it."""
    # (The first comparison takes a sixth of the time of `device.type`, which makes a string.)
    if device == _CPU or device.type != "cuda" or _compiling() or type(torch.empty(0)) is not torch.Tensor:
        # (PyTorch can't take all of NumPy's arrays, such as reversed ones, so this copies them. Where `torch.empty()`
        # gives another type, PyTorch traces without any numbers, as for an export: no such tensor may stay as a constant.)
        return torch.as_tensor(x.copy(), dtype=dtype, device=device)
    is_captured = torch.cuda.is_current_stream_capturing()
    key = (x.tobytes(), x.shape, x.dtype, dtype, device) if x.nbytes <= _MAX_BYTES_OF_A_CONSTANT else None
    result = _constants.get(key) if key is not None else None
    if result is None:
        # Not in a transform of `torch.func`, nor in inference mode, since others use it outside of these
        with torch._C._DisableFuncTorch(), torch.inference_mode(False):
            result = torch.from_numpy(x.copy()).to(dtype=dtype)
            if is_captured:  # Nothing may wait for the card, so the graph copies it at each replay, from memory that it keeps
                return result.pin_memory().to(device, non_blocking=True)
            result = result.to(device)
        if key is not None:
            _constants[key] = result
            if len(_constants) > _MAX_CONSTANTS:  # (Another thread may do the same)
                _constants.pop(next(iter(list(_constants))), None)
    if is_captured:
        _keep_for_graph(result)
    return result


def _keep_for_graph(x: torch.Tensor) -> None:
    """Keep the memory of a tensor, which the CUDA graph that is being captured reads at each replay, as long as that."""
    graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
    weakref.finalize(graph, lambda x: None, x).atexit = False


def _refuse_in_graph(what: str, advice: str = "") -> NoReturn:
    raise RuntimeError(
        f"{what} needs the values of a tensor, which nobody can read while a CUDA graph is captured.{advice} See the guide "
        "'Gradients with PyTorch and JAX'."
    )


def _send_setitem_here() -> None:
    """
    Make `torch.compile()` follow `Array` where it would skip it, without a word, and repair faults of PyTorch 2.16 that
    AeroSandbox's code meets: the changes of `_change_dynamo()`. They change private classes of PyTorch (`torch._dynamo`),
    once, and act only on an `Array`, or while it traces code of AeroSandbox; users' own compiled code keeps PyTorch's
    rules. Importing `torch._dynamo` takes seconds, which `torch.compile()` does as it is called: so this runs then
    (`_prepare_arrays_first()`), or as AeroSandbox loads what it knows of PyTorch, if `torch._dynamo` is loaded already; so
    before anything is traced. Else, for a way to `torch._dynamo` other than `torch.compile()`, at the first operation of
    an `Array` that it traces (`_dynamo_marked_constant`).
    """
    global _to_numpy, eagerly
    with _sending:
        if getattr(_send_setitem_here, "done", False):
            return
        _change_dynamo()
        _to_numpy, eagerly = torch.compiler.disable(_to_numpy), torch.compiler.disable(eagerly)
        _send_setitem_here.done = True  # ty: ignore[missing-attribute]


_sending = threading.Lock()


def _change_dynamo() -> None:
    """
    Change the methods of `torch._dynamo` in the table below, each where PyTorch's code is as AeroSandbox knows it (in
    2.16); the replaced method is the attribute `original` of the new one. A version where one differs keeps that one as
    it is, and warns once (`_warn_unchanged()`). Once PyTorch repairs a fault in its oldest version allowed, its row can go.
    """
    try:
        from torch import _numpy as tnp
        from torch._dynamo import symbolic_convert
        from torch._dynamo.source import is_constant_source
        from torch._dynamo.utils import numpy_operator_wrapper, proxy_args_kwargs
        from torch._dynamo.variables import ConstantVariable, misc
        from torch._dynamo.variables.builder import SourcelessBuilder, VariableBuilder, wrap_fx_proxy_cls
        from torch._dynamo.variables.builtin import BuiltinVariable, TypeVariable
        from torch._dynamo.variables.lists import BaseListVariable, SliceVariable
        from torch._dynamo.variables.tensor import NumpyNdarrayVariable
        from torch._dynamo.variables.torch_function import TensorWithTFOverrideVariable as Variable
        from torch._dynamo.variables.torch_function import can_dispatch_torch_function, dispatch_torch_function
    except ImportError:
        return _warn_unchanged(["all of them"])

    def has_array(x) -> bool:  # Also in a list, as for `numpy.stack([x, y])`
        if isinstance(x, BaseListVariable):
            return any(has_array(i) for i in x.items)
        return isinstance(x, Variable) and issubclass(x.class_type, Array)

    def setitem(original):
        def mp_ass_subscript_impl(self, tx, key, value):
            if value is None or not issubclass(self.class_type, Array) or not can_dispatch_torch_function(
                tx, (self, key, value), {}
            ):
                return original(self, tx, key, value)
            dispatch_torch_function(tx, SourcelessBuilder.create(tx, torch.Tensor.__setitem__), (self, key, value), {})
            return ConstantVariable.create(None)

        return mp_ass_subscript_impl

    in_place = {getattr(operator, f"i{name}") for name in "add sub mul truediv floordiv mod pow matmul and or xor".split()}

    def in_place_of_numpy(original):
        def _insert_op_in_graph(self, tx, args, kwargs):
            if self.fn in in_place and isinstance(args[0], NumpyNdarrayVariable) and any(map(has_array, args[1:])):
                raise TypeError(
                    "`y += x`, of an array `y` of NumPy and an array `x` of AeroSandbox, would leave `y` as it was under "
                    "`torch.compile()`; without it, NumPy fills `y` with NaN, since it can't hold the derivatives of `x`. "
                    "Write `y = y + x`."
                )
            return original(self, tx, args, kwargs)

        return _insert_op_in_graph

    def numpy_first(original):
        def _insert_op_in_graph(self, tx, args, kwargs):
            is_pair = len(args) == 2 and type(args[0]) is NumpyNdarrayVariable and not isinstance(args[1], BaseListVariable)
            if self.fn in (operator.matmul, operator.getitem) and is_pair and has_array(args[1]):
                if self.fn is operator.matmul:  # As `Array.__array_ufunc__()` does
                    name = ConstantVariable.create("matmul")
                    return SourcelessBuilder.create(tx, call).call_function(tx, [name, *args], {})
                wrapper = numpy_operator_wrapper(operator.getitem)  # As NumPy does
                proxy = tx.output.create_proxy("call_function", wrapper, *proxy_args_kwargs(args, {}))
                return wrap_fx_proxy_cls(NumpyNdarrayVariable, tx, proxy)
            return original(self, tx, args, kwargs)

        return _insert_op_in_graph

    def numpy_functions(original):
        def call_function(self, tx, args, kwargs):
            if any(has_array(x) for x in [*args, *kwargs.values()]):
                name = _name_of(self.value)
                ours = name in _FUNCTIONS or self.value in COMPOSITES or isinstance(self.value, np.ufunc)
                if ours and "out" not in kwargs and _function_at(name) is self.value:
                    name = ConstantVariable.create(name)
                    return SourcelessBuilder.create(tx, call).call_function(tx, [name, *args], kwargs)
            return original(self, tx, args, kwargs)  # As `Array.__array_function__()`: NumPy's own

        return call_function

    def reshape_by_a_number(original):
        def call_function(self, tx, args, kwargs):
            shape = args[1] if self.value is np.reshape and len(args) == 2 and args[1].is_python_constant() else None
            if shape is not None and type(shape.as_python_constant()) is int and _in_aerosandbox(tx):
                args = [args[0], ConstantVariable.create((shape.as_python_constant(),))]
            return original(self, tx, args, kwargs)

        return call_function

    def negative_steps(original):
        def _insert_op_in_graph(self, tx, args, kwargs):
            numpy_only = all(type(x) is not Variable for x in [*args, *kwargs.values()])
            if self.fn is operator.getitem and type(args[0]) is NumpyNdarrayVariable and numpy_only and not kwargs:
                if len(args) == 2 and has_negative_step(args[1]) and _in_aerosandbox(tx):
                    wrapper = numpy_operator_wrapper(_getitem_of_numpy)
                    proxy = tx.output.create_proxy("call_function", wrapper, *proxy_args_kwargs(args, {}))
                    return wrap_fx_proxy_cls(NumpyNdarrayVariable, tx, proxy)
            return original(self, tx, args, kwargs)

        return _insert_op_in_graph

    def has_negative_step(key) -> bool:
        parts = key.items if isinstance(key, BaseListVariable) else [key]
        constants = [
            p.as_python_constant() for p in parts if isinstance(p, (SliceVariable, ConstantVariable)) and p.is_python_constant()
        ]
        constants = [s for c in constants for s in (c if type(c) is tuple else (c,))]
        return any(type(s) is slice and type(s.step) is int and s.step < 0 for s in constants)

    def read_only(original):
        def wrap_numpy_ndarray(self, value):
            # A copy with the same strides, whose values it takes only as an example: the graph reads the array itself
            if isinstance(value, np.ndarray) and not value.flags.writeable and _in_aerosandbox(self.tx):
                value = _writable_copy(value)
            return original(self, value)

        return wrap_numpy_ndarray

    def constant_type(make):
        def change(original):
            def create_with_source(cls, value, source):
                if is_constant_source(source) and _in_aerosandbox(getattr(symbolic_convert.tls, "current_tx", None)):
                    return make(cls, value, source)
                return original(cls, value, source)

            return create_with_source

        return change

    def parameters(*names: str) -> Callable:
        return lambda f: list(inspect.signature(f).parameters) == list(names)

    store = _names_in(symbolic_convert.InstructionTranslatorBase.STORE_SUBSCR)
    generic_setitem = getattr(symbolic_convert, "generic_setitem", None)
    operators = parameters("self", "tx", "args", "kwargs")
    guard = {"install_guard", "make_guard", "GuardBuilder", "BUILTIN_MATCH"}
    # Whose method, its name, whether PyTorch's code is as AeroSandbox knows it, the new method of the original, and why
    changes = [
        # PyTorch writes `x[...] = new` of a subclass by its own rules, not by its `__setitem__()`, as for `x[0, :, i]`
        # (https://github.com/pytorch/pytorch/issues/212295)
        (Variable, "mp_ass_subscript_impl", lambda f: "generic_setitem" in store and generic_setitem is not None
         and "mp_ass_subscript_impl" in _names_in(generic_setitem) and parameters("self", "tx", "key", "value")(f),
         setitem, "`x[...] = new` of an array of AeroSandbox by NumPy's rules"),
        # `y += x` of an array `y` of NumPy and an `Array` would call `x.__iadd__(y)`, where NumPy gives NaN
        (BuiltinVariable, "_handle_insert_op_in_graph", lambda f: operators(f) and "dispatch_torch_function" in
         _names_in(f), in_place_of_numpy, "an error for `y += x` of an array `y` of NumPy and an array of AeroSandbox"),
        # `a @ x` and `a[x]` of an array `a` of NumPy and a tensor `x` become `x @ a` and `x[a]`: PyTorch swaps the
        # operands of the operators that have no reflected method of tensors
        # (https://github.com/pytorch/pytorch/issues/212409)
        (BuiltinVariable, "_handle_insert_op_in_graph", lambda f: operators(f) and "BUILTIN_TO_TENSOR_RFN_MAP" in
         _names_in(f), numpy_first, "`a @ x` and `a[x]` of an array `a` of NumPy and an array `x` of AeroSandbox"),
        # A function of NumPy of an `Array`, as `numpy.expand_dims(x, 0)` in `np.linspace()`, by NumPy's rules, as
        # `Array.__array_function__()` does
        (getattr(misc, "NumpyVariable", None), "call_function", operators, numpy_functions,
         "functions of NumPy of arrays of AeroSandbox by AeroSandbox's functions"),
        # `np.reshape(a, -1)` of an array of NumPy raises: PyTorch traces only a shape given as a tuple
        (getattr(misc, "NumpyVariable", None), "call_function", operators, reshape_by_a_number,
         "`np.reshape(a, -1)` of an array of NumPy"),
        # A negative step in the index of an array of NumPy takes the axis by its place in the index, as in `a[..., ::-1]`,
        # and other elements than NumPy with a start or stop, as in `a[5:2:-1]`, without an error
        # (https://github.com/pytorch/pytorch/issues/212410)
        (BuiltinVariable, "_handle_insert_op_in_graph", lambda f: operators(f) and "numpy_operator_wrapper" in _names_in(f)
         and _has_neg_step(tnp.ndarray.__getitem__), negative_steps, "negative steps in the index of an array of NumPy"),
        # A read-only array of NumPy becomes writable for good, or raises an error where it can't (of `np.frombuffer()`, or
        # a view of a read-only array; https://github.com/pytorch/pytorch/issues/211367): AeroSandbox's own are read-only, so
        # that nobody changes what others share
        (VariableBuilder, "wrap_numpy_ndarray", lambda f: {"writeable", "nditer"} <= _names_in(f), read_only,
         "read-only arrays of NumPy"),
        # `type(x)` of a part of a constant (the result of a function marked so, as NeuralFoil's models) raises
        # NotImplementedError for its guard, which a constant needs not
        *[(kind, "create_with_source", lambda f: _names_in(f) == guard and hasattr(symbolic_convert, "tls"), constant_type(make),
           "`type(x)` of a part of a constant") for kind, make in [
            (TypeVariable, lambda cls, value, source: cls(source=source)),
            (BuiltinVariable, lambda cls, value, source: cls(value, source=source)),
        ]],
    ]
    unchanged, changed = [], {}
    for owner, name, is_known, change, what in changes:
        static = inspect.getattr_static(owner, name, None)
        pytorchs = getattr(static, "__func__", static)
        while hasattr(pytorchs, "original"):  # (As before a reload of this module)
            pytorchs = pytorchs.original
        if pytorchs is None or not is_known(pytorchs):
            unchanged.append(what)
            continue
        original = changed.get((owner, name), pytorchs)  # Another row may have changed it already
        new = changed[owner, name] = change(original)
        new.original = original
        setattr(owner, name, classmethod(new) if isinstance(static, classmethod) else new)
    if unchanged:
        _warn_unchanged(list(dict.fromkeys(unchanged)))


def _in_aerosandbox(tx) -> bool:
    """
    Whether `torch.compile()` traces code of AeroSandbox now, or code that this calls, inlined into it: there it repairs the
    faults of PyTorch. By the traced code alone, not by the callers of a frame that it compiles on its own (as after a graph
    break), since others may call that, too: so AeroSandbox runs the functions of others that need a repair `untraced()`.
    """
    tx = tx and tx.output.current_tx  # The innermost function that it traces
    while tx is not None:
        if tx.f_globals.get("__name__", "").partition(".")[0] == "aerosandbox":
            return True
        tx = tx.parent
    return False


def _has_neg_step(getitem) -> bool:
    """Whether `__getitem__()` of `torch._numpy` reverses an axis for a negative step by its own rule (in PyTorch 2.16)."""
    return any(getattr(code, "co_name", None) == "neg_step" for code in getitem.__code__.co_consts)


def _getitem_of_numpy(a, index):
    """
    `a[index]` of an array of NumPy, as `torch.compile()` traces one (`torch._numpy.ndarray`), by NumPy's rules, with a
    negative step in the index: PyTorch 2.16 reverses axis i for one at place i of the index, also after `...` or
    `None`, and takes other elements for one with a start or stop. So this reverses each such axis first, and takes the
    same elements by a positive step.
    """
    from torch import _numpy as tnp

    key = index if type(index) is tuple else (index,)
    # The axes that each part of the index takes: a mask as many as it has
    is_mask = ["bool" in str(getattr(s, "dtype", "")) for s in key]
    sizes = [0 if s is None or s is Ellipsis else getattr(s, "ndim", 1) if m else 1 for s, m in zip(key, is_mask)]
    ellipsis = next((i for i, s in enumerate(key) if s is Ellipsis), len(key))
    tensor, new = a.tensor, []
    for i, s in enumerate(key):
        if type(s) is slice and s.step is not None and s.step < 0:
            axis = sum(sizes[:i]) if i < ellipsis else -sum(sizes[i:])
            tensor, n = torch.flip(tensor, (axis,)), tensor.shape[axis]
            if s.start is None and s.stop is None:
                s = slice(None, None, -s.step)
            else:
                start, stop, step = s.indices(int(n))
                s = slice(n - 1 - start, n - 1 - stop, -step)
        new.append(s)
    return tnp.ndarray(tensor)[tuple(new) if type(index) is tuple else new[0]]


def _writable_copy(a: np.ndarray) -> np.ndarray:
    """A writable copy of an array of NumPy, with the same strides (which `torch.compile()` checks)."""
    low, high = np.lib.array_utils.byte_bounds(a)
    memory = np.empty((high - low) // a.itemsize, a.dtype)
    start = (a.__array_interface__["data"][0] - low) // a.itemsize
    copy = np.lib.stride_tricks.as_strided(memory[start:], a.shape, a.strides)
    copy[...] = a
    return copy


def _names_in(function) -> set[str]:
    """The global and attribute names that a function uses, also through the functions that wrap it (its decorators)."""
    function = inspect.unwrap(function)
    inner = [cell.cell_contents for cell in function.__closure__ or () if inspect.isfunction(cell.cell_contents)]
    return {*function.__code__.co_names, *[name for f in inner for name in f.__code__.co_names]}


def _warn_unchanged(what: list[str]) -> None:
    import warnings

    warnings.warn(
        f"AeroSandbox does not know how this version of PyTorch ({torch.__version__}) compiles these, so under "
        f"`torch.compile()` they follow PyTorch's rules, which can differ from NumPy's without an error: {'; '.join(what)}. "
        "PyTorch 2.16 is checked. Use it, or `torch.compiler.disable()` for a function that does these.",
        stacklevel=2,
    )


# While it traces, `torch.compile()` calls a function so marked, instead of tracing it
_send_setitem_here._dynamo_marked_constant = True  # ty: ignore[missing-attribute]


def _masks_as_integers(function, args):
    """PyTorch refuses a mask in a subtraction; NumPy takes it as integers there, as in `1 - np.max(mask)`, unless both are."""
    is_subtraction = function is torch.Tensor.__sub__ or function is torch.Tensor.__rsub__ or function is torch.subtract
    if not is_subtraction or len(args) != 2:  # (Not a set of them: `torch.compile()` cannot look functions up in it)
        return args
    is_mask = [isinstance(x, torch.Tensor) and x.dtype == torch.bool for x in args]
    return args if is_mask[0] == is_mask[1] else [x.long() if m else x for x, m in zip(args, is_mask)]


def _apply(function, args, kwargs=None):
    """Call a function of PyTorch. Results of integers and masks have NumPy's precision, such as `np.sum(x > 0) / 3`."""
    kwargs = kwargs or {}
    # `torch.compile` cannot trace a write to `__class__`: while it compiles, `_wrap()` makes the `Array`
    compiling = _compiling()
    if compiling:
        # (It cannot catch the error of PyTorch below.) A mask keeps its precision for what follows, as without it
        result = function(*_masks_as_integers(function, args), **kwargs)
        if type(result) is torch.Tensor and any([result is x for x in [*args, *kwargs.values()]]):
            result = result.view_as(result)  # As in `_adopt()`, for `x = np.asarray(x)` of a tensor that it was given
    else:
        try:
            result = function(*args, **kwargs)
        except RuntimeError:
            if _masks_as_integers(function, args) is args:
                raise
            result = function(*_masks_as_integers(function, args), **kwargs)
    if type(result) is torch.Tensor and not kwargs and result.is_floating_point() and not compiling:
        # The common case, at once: the same as below, for floats from floats, as in `x * y`
        first = args[0]
        if isinstance(first, torch.Tensor) and first.is_floating_point():
            if all([result is not x for x in args]):
                result.__class__ = Array
                return result
    if isinstance(result, torch.Tensor) and result.is_floating_point():
        source = _find(args)
        if source is not None and not source.is_floating_point():
            dtype = _get_precision(source) or torch.float64
            args = [x.to(dtype) if isinstance(x, torch.Tensor) else x for x in args]
            result = function(*args, **kwargs)
        elif source is not None and result.dtype != source.dtype and compiling:
            # A number of NumPy, as `np.float64(1.5) / x`, comes as a tensor of no axes there, whose precision PyTorch leaves
            # out with integers: so they get it, or their own, as `_tensor()` gives such a number without compiling
            ints = [x for x in args if isinstance(x, torch.Tensor) and not x.is_floating_point()]
            if ints:
                dtype = _get_precision(ints[0]) or source.dtype
                args = [x.to(dtype) if isinstance(x, torch.Tensor) else x for x in args]
                result = function(*args, **kwargs)
    args = [*args, *kwargs.values()]
    if type(result) is torch.Tensor and not compiling and id(result) not in map(id, args):
        # This is new, so nobody else has it. `as_subclass()` would be one more step to differentiate.
        result.__class__ = Array
    return _wrap(result, args)


_OPERATORS = (
    "add radd sub rsub mul rmul truediv rtruediv floordiv rfloordiv mod rmod pow rpow "
    "matmul lt le gt ge eq ne and or"
)

_TENSORS_AND_NUMBERS = {Array, torch.Tensor, float, int, bool}

for _name in _OPERATORS.split():

    def _operator(
        self, other, _original=getattr(torch.Tensor, f"__{_name}__"), _is_matmul=_name == "matmul"
    ):
        # (NumPy's own arrays are of no library: `torch.compile()` cannot trace how `library_of()` finds that the first time)
        is_numpy = isinstance(other, (np.ndarray, np.generic))
        if type(other) not in _TENSORS_AND_NUMBERS and not is_numpy:
            if library_of(other) == "unsolved":
                return NotImplemented
            is_numpy = type(other).__module__.partition(".")[0] == "pandas"  # A series or a data frame, by its values
        with torch._C.DisableTorchFunctionSubclass():
            if is_numpy:
                other = _tensor(other, self)
            elif type(other) is float and self.ndim == 0 and self.dtype != torch.float64 and self.is_floating_point():
                # Under `torch.func.jacfwd()`, PyTorch takes a float as a tensor of double precision in the derivatives of
                # a number (a tensor of no axes), which then become double: so it gets the precision of `self`. Remove this
                # once PyTorch fixes https://github.com/pytorch/pytorch/issues/207479
                other = torch.full((), other, dtype=self.dtype, device=self.device)
            # PyTorch multiplies matrices of one type only, not of integers and floats, or of single and double precision
            if _is_matmul and isinstance(other, torch.Tensor) and other.dtype != self.dtype:
                self, other = _promote([self, other])
            return _apply(_original, [self, other])

    setattr(Array, f"__{_name}__", _operator)

_REFLECTED = {f"__{name}__": f"__r{name}__" for name in _OPERATORS.split() if f"r{name}" in _OPERATORS.split()} | {
    "__lt__": "__gt__", "__gt__": "__lt__", "__le__": "__ge__", "__ge__": "__le__", "__eq__": "__eq__", "__ne__": "__ne__"
}
_IN_PLACE = "add sub mul truediv pow floordiv mod and or xor lshift rshift"
for _name in _IN_PLACE.split():
    # `x += y`, `x //= y` and the others make a new tensor, as for a NumPy number, and as `x @= y` does. In PyTorch, they
    # would also change all other names of `x`.
    setattr(Array, f"__i{_name}__", getattr(Array, f"__{_name}__"))

_READS = {
    "__bool__": "`if x:`, or `bool(x)`,",
    "__float__": "`float(x)`",
    "__int__": "`int(x)`",
    "__index__": "A tensor as a number of Python, as in `range(x)`,",
    "item": "`x.item()`",
    "tolist": "`x.tolist()`",
}
for _name, _what in _READS.items():
    # While a CUDA graph is captured, PyTorch's own error does not say what went wrong
    def _read(self, *args, _original=getattr(torch.Tensor, _name), _what=_what):
        if _is_captured(self):
            _refuse_in_graph(_what, " Use `np.where()` instead of `if`, and `np.maximum()` instead of `max()`.")
        return _original(self, *args)

    setattr(Array, _name, _read)


def _functions_of_operators() -> dict[object, str]:
    """
    The names of the methods of `Array` by the functions that `torch.compile()` sends to `Array.__torch_function__()` in their place, as
    it finds them (`populate_builtin_to_tensor_fn_map()` of `torch._dynamo`): it ignores the methods, and would compute by
    PyTorch's rules where NumPy's differ, as for `mask * 1.5` (in single precision) and `x += y` (in place). For a
    reversed operator, as in `1 - x`, it sends `x` first. An explicit `x.mul(y)` is the same function as `x * y` there.
    """
    seen = []

    class _Record(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            seen.append(func)
            return func(*args, **(kwargs or {}))

    methods = {}
    with _Record():
        for name in [*_OPERATORS.split(), *[f"i{name}" for name in _IN_PLACE.split()]]:
            is_reversed = name.startswith("r")
            is_of_bits = name.removeprefix("i") in ("and", "or", "xor", "lshift", "rshift")
            x = torch.ones(1, dtype=torch.long if is_of_bits else torch.float64)
            operation = getattr(operator, name[is_reversed:] + "_" * (name in ("and", "or")))
            operation(*((1, x) if is_reversed else (x.clone(), x)))
            methods.setdefault(seen[-1], f"__{name}__")
    return methods


def _copy(self, deep: bool) -> Array:
    """
    A copy, as PyTorch makes it of a leaf: a new leaf (of the same memory for `copy.copy()`). PyTorch refuses to copy the
    result of a calculation, which this clones, with its derivatives.
    """
    if not self.is_leaf:
        return self.clone()
    new = self.detach().clone() if deep else self.detach()
    return new.requires_grad_(self.requires_grad)


def _reduce_ex(self, protocol):
    """
    As a plain tensor, or a plain `torch.nn.Parameter` (an `Array` with `_is_param`): else a file names this module, and
    `torch.load()` refuses it without `weights_only=False`, and fails without AeroSandbox.
    """
    plain = self.as_subclass(torch.Tensor)
    if getattr(self, "_is_param", False):
        plain = torch.nn.Parameter(plain.detach(), self.requires_grad)
    return plain.__reduce_ex__(protocol)


Array.__deepcopy__ = lambda self, memo: _copy(self, deep=True)
Array.__copy__ = lambda self: _copy(self, deep=False)  # ty: ignore[missing-attribute]
Array.__reduce_ex__ = _reduce_ex  # ty: ignore[invalid-assignment]
# In PyTorch, this is the same tensor, so that `y = +x; y[0] = 5` changes `x`, too
Array.__pos__ = lambda self: self.clone()
# PyTorch formats only its own class, as in `f"{x:.3f}"`
Array.__format__ = lambda self, format_spec: eagerly(  # (Which `torch.compile()` can't trace)
    format, self.as_subclass(torch.Tensor), format_spec
)


def _value_of(x):
    return get_value(x) if isinstance(x, torch.Tensor) else x


def _move(function, x, *args, **kwargs):
    """
    Apply a function of NumPy that only moves the elements of an array, such as `np.repeat()`, or an index.

    NumPy moves their numbers. Zero stands for the zeros that some of these functions add, such as `np.tril()`.
    """

    def value_of(i):
        if isinstance(i, torch.Tensor) and is_symbolic(i):
            raise ValueError(
                f"`np.{function.__name__}()` needs the values of its arguments other than the array, which "
                "`torch.vmap()` and the capture of a CUDA graph do not have. Pass them from outside, as NumPy's arrays."
            )
        return _value_of(i)

    numbers = np.arange(1, x.numel() + 1).reshape(x.shape)
    numbers = np.asarray(function(numbers, *tree(value_of, args), **tree(value_of, kwargs)))
    is_zero = numbers == 0
    result = torch.Tensor.__getitem__(x.reshape(-1), _constant(np.maximum(numbers - 1, 0), x.device))
    return result.masked_fill(_constant(is_zero, x.device), 0) if is_zero.any() else result


def _is_array(i) -> bool:
    return isinstance(i, (list, np.ndarray, torch.Tensor))


def _runs_backwards(i) -> bool:
    return isinstance(i, slice) and (i.step or 1) < 0


def _is_0d(i) -> bool:
    """An array of no axes, which NumPy takes as an array, and PyTorch as a number."""
    return isinstance(i, (torch.Tensor, np.ndarray)) and i.ndim == 0


def _as_arrays(x: torch.Tensor, index) -> tuple[tuple, tuple[int, ...]]:
    """
    Return an index of arrays only, which takes from `x` what NumPy takes with `index`, and the shape that NumPy gives, for
    an index with arrays whose values `torch.vmap()` or the capture of a CUDA graph do not have, so that NumPy can't move
    the numbers (see `_move()`).

    PyTorch alone can put the axes elsewhere: it puts those of `x[0, :, i]` last, and under `torch.vmap()`, its axis of
    the batch separates the arrays from slices before them, so that `x[:, i] = new` writes elsewhere. It also takes an
    index of no axes by its value, which `torch.vmap()` does not have under derivatives. With arrays only, of at least one
    axis, the axes are those of the arrays, broadcast together.
    """
    parts: list = []
    new_axes = set()  # The ids of the arrays for `True`, which index a new axis, not one of `x`
    for i in index if isinstance(index, tuple) else (index,):
        if isinstance(i, (bool, np.bool_)) and i:  # As in NumPy: a mask of no axes, which adds an axis of one
            parts.append(torch.zeros(1, dtype=torch.long, device=x.device))
            new_axes.add(id(parts[-1]))
        elif isinstance(i, (bool, np.bool_)) or getattr(i, "dtype", None) in (torch.bool, np.bool_):
            if lacks_values(i) or isinstance(i, (bool, np.bool_)):
                raise ValueError(
                    "Under `torch.vmap()`, or while a CUDA graph is captured, a mask whose values are not known can't index, "
                    "nor a mask together with arrays of the batch: the number of elements is not known. Use `np.where()`."
                )
            parts += (
                torch.nonzero(torch.as_tensor(i, device=x.device), as_tuple=True)
                if _compiling()
                else [_constant(k, x.device) for k in np.nonzero(_value_of(i))]
            )
        elif isinstance(i, torch.Tensor):
            parts.append(i.to(x.device))
        elif _is_array(i) or isinstance(i, (int, np.integer)):
            parts.append(torch.as_tensor(i, device=x.device) if _compiling() else _constant(np.asarray(i), x.device))
        else:
            parts.append(i)
    arrays = [k for k, i in enumerate(parts) if isinstance(i, torch.Tensor)]
    # Separated by a slice, `None` or `...`, the axes of the arrays come first, as in NumPy
    is_together = not arrays or arrays[-1] - arrays[0] == len(arrays) - 1
    rest = x.ndim - sum([i is not None and i is not ... and id(i) not in new_axes for i in parts])
    k = next((k for k, i in enumerate(parts) if i is ...), len(parts))
    parts[k : k + 1] = [slice(None)] * rest
    block = torch.broadcast_shapes(*[i.shape for i in parts if isinstance(i, torch.Tensor)])
    first = next((k for k, i in enumerate(parts) if isinstance(i, torch.Tensor)), len(parts))
    start = sum([not isinstance(i, torch.Tensor) for i in parts[:first]]) if is_together else 0
    axis, sizes, ranges = 0, [], []
    for i in parts:
        if isinstance(i, slice):
            low, _, step = indices = i.indices(x.shape[axis])  # (`torch.arange()` of an empty range can be not empty)
            ranges.append(low + step * torch.arange(len(range(*indices)), device=x.device))
        if not isinstance(i, torch.Tensor):
            sizes.append(len(ranges[-1]) if isinstance(i, slice) else 1)
        axis += i is not None and id(i) not in new_axes
    shape = (*sizes[:start], *block, *sizes[start:])
    ndim, b, result = max(len(shape), 1), 0, []
    for i in parts:
        if id(i) in new_axes:
            continue
        if isinstance(i, torch.Tensor):
            after = len(shape) - start - len(block)
            result.append(i.reshape((1,) * (ndim - after - i.ndim) + tuple(i.shape) + (1,) * after))
            continue
        if isinstance(i, slice):
            p = b if b < start else b + len(block)
            result.append(ranges.pop(0).reshape((1,) * p + (-1,) + (1,) * (ndim - p - 1)))
        b += 1
    return tuple(result), shape


def _lists_as_arrays(index, x: torch.Tensor):
    """Take a list of tensors as one array, as NumPy does. PyTorch takes `x[[t0, t1]]` as `x[t0, t1]`."""

    def convert(i):
        if type(i) is not list:
            return i
        if _find(i) is not None:
            return _tensor(i, x)
        if _compiling():  # `torch.compile()` can't trace what the functions below ask arrays of NumPy
            return torch.as_tensor(i, dtype=None if i else torch.long, device=x.device)
        return np.asarray(i, dtype=None if i else int)

    if type(index) is list:
        return convert(index)
    if type(index) is tuple and list in map(type, index):
        return tuple(map(convert, index))
    return index


def _on_device(index, x: torch.Tensor):
    """An index with arrays of NumPy as one of tensors on the GPU of `x`. PyTorch would copy them there in each call."""

    def convert(i):
        if not isinstance(i, np.ndarray) or i.ndim == 0:
            return (i,)
        return tuple(_constant(k, x.device) for k in (np.nonzero(i) if i.dtype == bool else (i,)))

    if isinstance(index, np.ndarray):
        index = (index,)
    if type(index) is tuple and np.ndarray in map(type, index):
        if any([getattr(i, "dtype", None) == bool for i in index]) and _find(index) is None:
            np.broadcast_to(0, x.shape)[index]  # An error if the shape of a mask is not that of `x`
        return tuple([k for i in index for k in convert(i)])
    return index


def _getitem(self, index):
    index = _lists_as_arrays(index, self)
    parts = index if isinstance(index, tuple) else (index,)
    # PyTorch refuses slices that run backwards. If numbers or `...` separate arrays, it can have another order of axes.
    needs_numpy = any([_runs_backwards(i) for i in parts]) or (
        any([i is ... or isinstance(i, (int, np.integer)) or _is_0d(i) for i in parts])
        and any([_is_array(i) and not _is_0d(i) for i in parts])
    )
    with torch._C.DisableTorchFunctionSubclass():
        # While `torch.compile()` traces, the values are not known either
        if _in_batch(index) or (needs_numpy and _compiling()):
            index, shape = _as_arrays(self, index)
            return _apply(torch.reshape, [torch.Tensor.__getitem__(self, index), shape])
        if needs_numpy:
            return _apply(_move, [operator.getitem, self, index])
        return _apply(torch.Tensor.__getitem__, [self, _on_device(index, self) if self.is_cuda else index])


def _in_batch(index) -> bool:
    """
    Return whether an index holds tensors without values, in `torch.vmap()` or the capture of a CUDA graph. Fast for plain
    numbers.
    """
    if type(index) is tuple:
        return any([isinstance(i, torch.Tensor) and is_symbolic(i) for i in index])
    return isinstance(index, torch.Tensor) and is_symbolic(index)


def _setitem(self, index, new):
    index = _lists_as_arrays(index, self)
    parts = index if isinstance(index, tuple) else (index,)
    with torch._C.DisableTorchFunctionSubclass():
        new = _tensor(new, self).to(self.dtype)
        needs_numpy = any([_runs_backwards(i) or _is_array(i) for i in parts])
        # While `torch.compile()` traces, the values are not known either
        if _in_batch(index) or (needs_numpy and _compiling()):
            index, shape = _as_arrays(self, index)
            new = torch.broadcast_to(new, shape).reshape(torch.broadcast_shapes(*[i.shape for i in index]))
            return torch.Tensor.__setitem__(self, index, _last_of_repeats(self, index, new))
        if needs_numpy:
            numbers = np.arange(self.numel()).reshape(self.shape)
            numbers = numbers[tree(_value_of, index)]
            new = torch.broadcast_to(new, numbers.shape).reshape(-1)
            # The last one stays if a position repeats, and only that one has a derivative
            numbers, last = np.unique(numbers.ravel()[::-1], return_index=True)
            new = new[_constant(new.numel() - 1 - last, new.device)]
            index = tuple(_constant(i, self.device) for i in np.unravel_index(numbers, self.shape))
        torch.Tensor.__setitem__(self, index, new)


def _last_of_repeats(x: torch.Tensor, index: tuple, new: torch.Tensor) -> torch.Tensor:
    """
    Where `x[index] = new` meets a position more than once, the last value, as in NumPy, at each of them, and only its
    derivative: PyTorch keeps any one of them, and gives each its derivative. (NumPy finds them for `_setitem()`.)
    """
    position = torch.zeros((), dtype=torch.long, device=x.device)
    for i, n in zip(index, x.shape):
        position = position * n + i % n
    position = torch.broadcast_to(position, new.shape).reshape(-1)
    order = torch.arange(len(position), device=x.device)
    last = torch.full((x.numel(),), -1, device=x.device).scatter_reduce(0, position, order, "amax")[position]
    values = new.reshape(-1)
    return torch.where(last == order, values, values.detach()[last]).reshape(new.shape)


Array.__getitem__, Array.__setitem__ = _getitem, _setitem
# Constant, so that `torch.compile()` does not compile again when it changes
_UNDER_COMPILE = {torch.Tensor.__getitem__: "__getitem__", torch.Tensor.__setitem__: "__setitem__"} | _functions_of_operators()


def _method_under_compile(func) -> str | None:
    """
    The name of the method of `Array` that `torch.compile()` skips, for the function of PyTorch that it sends to
    `Array.__torch_function__()` in its place. It sends the same function for `x * y` as for `x.mul(y)`: only the
    operator is a method of `Array` (NumPy's rules); the method of PyTorch does what PyTorch says, also in place
    (`x.add_(y)`). So this looks at what sends it: an operator of Python (`_handle_insert_op_in_graph()` of
    `torch._dynamo`), or anything else. It raises where it cannot tell.
    """
    name = _UNDER_COMPILE.get(func)
    if name is None or name in ("__getitem__", "__setitem__"):
        return name
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_name != "dispatch_torch_function":
        frame = frame.f_back
    if frame is None or frame.f_back is None:
        raise RuntimeError(
            f"AeroSandbox cannot tell whether `torch.compile()` of this version of PyTorch ({torch.__version__}) traces "
            f"an operator or the method `{func.__name__}()` of an array: they follow different rules. PyTorch 2.16 is "
            "checked. Use it, or `torch.compiler.disable()` for this function."
        )
    return name if frame.f_back.f_code.co_name == "_handle_insert_op_in_graph" else None


# Called, not traced: `torch.compile()` does not find the functions of PyTorch in a dict of them as keys, and keeps a
# name, not a function, as the constant result
_method_under_compile._dynamo_marked_constant = True  # ty: ignore[missing-attribute]


# `torch.compile()` imports `torch._dynamo` as it is called: this prepares it for `Array` then, before it traces. (So do
# `nn.Module.compile()` and `torch.compiler.compile()`, which call it.)
def _prepare_arrays_first(compile: Callable) -> Callable:
    @functools.wraps(compile)
    def prepare_and_compile(*args, **kwargs):
        _send_setitem_here()
        return compile(*args, **kwargs)

    setattr(prepare_and_compile, "_prepares_arrays_of_aerosandbox", True)
    return prepare_and_compile


if "torch._dynamo" in sys.modules:
    _send_setitem_here()
if not hasattr(torch.compile, "_prepares_arrays_of_aerosandbox"):  # (Not twice, as for `importlib.reload()`)
    setattr(torch, "compile", _prepare_arrays_first(torch.compile))


def _without_derivatives(x):
    while torch._C._functorch.is_gradtrackingtensor(x):  # In `torch.func.grad()`
        x = torch._C._functorch.get_unwrapped(x)
    return x


def is_symbolic(x) -> bool:
    # At the reference of `hold_at()`, too, so that its run takes the same path
    return _is_captured(x) or is_at_reference() or _in_vmap(x)


def _in_vmap(x) -> bool:
    # Not while `torch.compile()` traces, which cannot trace the functions of functorch (a graph break, and no whole graph
    # with an index of tensors). `get_value()` then breaks the graph and gives the values, as without it. So under
    # `torch.compile(torch.vmap(f))`, this does not see the batch: what needs values there raises an error.
    return not _compiling() and torch._C._functorch.is_batchedtensor(_without_derivatives(x))


def get_value(x) -> np.ndarray:
    return np.full(x.shape, np.nan) if is_symbolic(x) else _read_value(x)


def _read_value(x) -> np.ndarray:
    with torch._C._DisableFuncTorch():
        return _without_derivatives(x).detach().cpu().numpy()


def value_to_hold(x) -> np.ndarray:
    """
    The value of `x` for `hold()`, also at the reference of `hold_at()`. In a batch of `torch.vmap()`, it is that of all
    cases if they have the same. NaN if they differ, or while a CUDA graph is captured.
    """
    if not (_is_captured(x) or _in_vmap(x)):
        return _read_value(x)
    cases = read_cases(x)
    return np.full(x.shape, np.nan) if cases is None or differ(cases) else cases[0]


def get_cases(x) -> np.ndarray | None:
    """
    Return the values of all cases of the batches of `torch.vmap()`, along the first axis. None while a CUDA graph is
    captured, which knows none.
    """
    return None if is_at_reference() else read_cases(x)


def read_cases(x) -> np.ndarray | None:
    x = _without_derivatives(x)
    if _is_captured(x):
        return None
    if not _in_vmap(x):
        return _read_value(x)[None]
    axis = torch._C._functorch.maybe_get_bdim(x)
    cases = read_cases(torch._C._functorch.get_unwrapped(x))
    return None if cases is None else np.moveaxis(cases, axis + 1, 1).reshape(-1, *x.shape)


leaves = _pytree.tree_leaves


def on_host(x):
    """Return a tree with its tensors on the CPU, for the reference of `hold_at()`: a graph can't be captured otherwise."""
    if not any(isinstance(i, torch.Tensor) for i in leaves(x)):
        return x
    return _pytree.tree_map(lambda x: x.detach().cpu() if isinstance(x, torch.Tensor) else x, x)


def is_on_gpu(x) -> bool:
    """Whether a tree has a tensor on a GPU, with which a CUDA graph can be captured."""
    return any(isinstance(i, torch.Tensor) and (i.is_cuda or _is_captured(i)) for i in leaves(x))


def run_at_reference(f: Callable, reference: tuple, args: tuple) -> None:
    """
    Run `f` at the arguments `reference`, of the types of `args`, for its choices, see `hold_at()`: on the CPU while a CUDA
    graph is captured, since it reads their values.
    """

    def convert(r, x) -> Any:
        if not isinstance(x, torch.Tensor):
            return r
        r = torch.as_tensor(r, dtype=x.dtype, device="cpu" if _is_captured(x) else x.device)
        if x.requires_grad and torch._C._functorch.maybe_current_level() is None:
            r = r.clone().requires_grad_()
        return adopt(r) if isinstance(x, Array) else r

    f(*_pytree.tree_map(convert, reference, args))


def needs_derivatives(x) -> bool:
    while torch._C._functorch.is_batchedtensor(x):  # A batch of `torch.vmap()` has the derivatives of its cases
        x = torch._C._functorch.get_unwrapped(x)
    return (
        (torch.is_grad_enabled() and x.requires_grad)
        or torch._C._functorch.is_functorch_wrapped_tensor(x)
        or torch.autograd.forward_ad.unpack_dual(x).tangent is not None
    )


def change_precision(x, dtype=None):
    if dtype is not None and not isinstance(dtype, torch.dtype):  # As NumPy takes it, such as "float32" (a device to `to()`)
        dtype = getattr(torch, np.dtype(dtype).name)
    return x.to(dtype or torch.float64) if x.is_floating_point() else x


def adopt(x) -> Array:
    if _modes.active:  # A new alias of a tensor, which `_Inputs` and `_Replace` must know (PyTorch sends them no `as_subclass()`)
        return _modes.active[-1].adopt(x)
    return _adopt(x)


def _adopt(x) -> Array:
    if isinstance(x, Array):
        return x
    # `maybe_current_level()`, `maybe_get_level()` and `temporarily_pop_interpreter_stack()` are private functions of PyTorch.
    # They are in PyTorch 2.16.
    level = torch._C._functorch.maybe_current_level()
    if level is None or torch._C._functorch.maybe_get_level(x) >= level:
        # While `torch.compile()` traces, of a view, which shares the memory as well: else `x = np.adopt(x)` of a tensor
        # that it was given, with a graph break after it, raises an error of PyTorch 2.16 ("KeyError: 'x'")
        return (x.view_as(x) if _compiling() else x).as_subclass(Array)
    # A tensor from outside of a transform, such as one that `torch.func.grad()` gives back in an object, as it ends. The
    # transform would make the new tensor one of its own, which is no longer valid once it ends, so this leaves it out.
    with torch._functorch.pyfunctorch.temporarily_pop_interpreter_stack():
        return _adopt(x)


def stop_derivatives(x):
    return x.detach()


def gradient(f, x: torch.Tensor) -> Array:
    # PyTorch 2.16 can't trace NumPy or `Array` inside `torch.func.grad()`: so `torch.compile()` runs it as it is
    return eagerly(_gradient, f, x)


def _gradient(f, x: torch.Tensor) -> Array:
    return adopt(_made_here(torch.func.grad(lambda x: f(adopt(x)))(x)))


def jacobian(f, x: torch.Tensor, has_aux: bool = False):
    return eagerly(_jacobian, f, x, has_aux)  # As `gradient()`


def _jacobian(f, x: torch.Tensor, has_aux: bool = False):
    from torch.autograd import forward_ad

    in_transform = torch._C._functorch.maybe_current_level() is not None  # As in `torch.vmap()`
    if in_transform or forward_ad._current_level >= 0:  # `forward_ad` can't go through these
        # Nor can `jacfwd()` go through a `forward_ad` of somebody else
        differentiate = torch.func.jacfwd if in_transform else torch.func.jacrev
        # (Their results are plain tensors, whose operators keep none of the rules of `Array`)
        if not has_aux:
            return adopt(_made_here(differentiate(lambda x: f(adopt(x)))(x)))
        split, join = split_aux(
            lambda x: f(adopt(x)),
            _pytree.tree_flatten,
            lambda layout, leaves: _pytree.tree_unflatten(leaves, layout),
        )
        jacobian, arrays = _made_here(differentiate(split, has_aux=True)(x))
        return adopt(jacobian), join([adopt(a) for a in arrays])
    # PyTorch's own forward mode, one input at a time. (With `jacfwd()`, derivatives of single precision get double.)
    columns, aux = [], None
    for i, direction in enumerate(
        torch.eye(x.numel(), dtype=x.dtype, device=x.device)
    ):
        with forward_ad.dual_level():
            y = f(adopt(forward_ad.make_dual(x, direction.reshape(x.shape))))
            if has_aux:  # From the first run
                y, aux = y[0], aux if i else y[1]
            value, derivative = forward_ad.unpack_dual(y)
            columns.append(
                torch.zeros_like(value) if derivative is None else derivative
            )
    jacobian = adopt(torch.stack(columns, -1).reshape(value.shape + x.shape))
    return (jacobian, aux) if has_aux else jacobian


def vectorize(f):
    vectorized = torch.vmap(f)
    return lambda *args, **kwargs: _made_here(vectorized(*args, **kwargs))


def _made_here(result):
    """
    `result`, of a transform of PyTorch, such as `torch.func.grad()`, with its tensors known as made here to the `_Inputs`
    that runs now: no function of PyTorch that it sees gives them, since the transform unwraps them itself, and they would
    count as tensors from elsewhere, inputs of a root, whose tangents may be NaN where nothing depends on them.
    """
    for mode in _modes.active:
        if isinstance(mode, _Inputs):
            mode.add_made(_tensors_in(result, []))
    return result


class _Solve(torch.autograd.Function):
    """
    Solve linear equations with a sparse matrix that SciPy factorized: `get_factors(numbers)` gives the factors of the
    matrix with the entries that the tensor `entries` holds, or of its own matrix if `entries` is None. In a batch of
    `torch.vmap()` whose cases have entries of their own, it solves for one case after the other.

    The solution is linear in `b`, so its derivatives are the solutions for the derivatives of `b`. For `b == 0`, this needs
    no factors, so that an error comes only if somebody needs derivatives.
    """

    @staticmethod
    def forward(b, entries, get_factors, trans):
        if _is_captured(b):
            _refuse_in_graph("The derivative of what a solver found")
        if not b.any():
            return torch.zeros_like(b)
        columns = b.detach().cpu().numpy().astype(float).reshape(len(b), -1)
        numbers = None if entries is None else np.asarray(_read_value(entries), float)
        x = get_factors(numbers).solve(columns, trans).reshape(b.shape)
        return torch.as_tensor(x, dtype=b.dtype, device=b.device)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.settings = inputs[1:]

    @staticmethod
    def backward(ctx, gradient):  # ty: ignore[incompatible-method-override]  # As PyTorch's examples have it
        entries, get_factors, trans = ctx.settings
        x = _Solve.apply(gradient, entries, get_factors, "N" if trans == "T" else "T")
        return x, None, None, None

    @staticmethod
    def jvp(ctx, tangent, *_):  # ty: ignore[incompatible-method-override]  # As PyTorch's examples have it
        return _Solve.apply(tangent, *ctx.settings)

    @staticmethod
    def vmap(info, in_dims, b, entries, get_factors, trans):  # ty: ignore[incompatible-method-override]  # As PyTorch's examples have it
        if in_dims[1] is None:  # One matrix: the cases are columns of one solve
            return _Solve.apply(b.movedim(in_dims[0], -1), entries, get_factors, trans), b.ndim - 1
        cases = [
            _Solve.apply(b if in_dims[0] is None else b.select(in_dims[0], i), entries.select(in_dims[1], i), get_factors, trans)
            for i in range(info.batch_size)
        ]
        return torch.stack(cases), 0


class _Modes(threading.local):
    def __init__(self):
        self.active: list = []  # `_Inputs` and `_Replace` that run now, the newest last


_modes = _Modes()


class _Mode(torch.overrides.TorchFunctionMode):
    def __enter__(self):
        _modes.active.append(self)
        return super().__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb):
        _modes.active.remove(self)
        return super().__exit__(exc_type, exc_val, exc_tb)


def _tensors_in(tree, found: list) -> list:
    """
    Add the tensors in the arguments or results of a function of PyTorch to `found`, as `_pytree.tree_leaves()` finds them:
    these are mostly tensors, numbers, and lists or tuples of them, which this goes through faster, since the modes above
    look at each operation of a residual.
    """
    if isinstance(tree, torch.Tensor):
        found.append(tree)
    elif type(tree) is tuple or type(tree) is list:
        for x in tree:
            _tensors_in(x, found)
    elif type(tree) is dict:
        _tensors_in(list(tree.values()), found)
    elif isinstance(tree, (tuple, list, dict)):
        found += [x for x in _pytree.tree_leaves(tree) if isinstance(x, torch.Tensor)]
    return found


def _map_tensors(change, tree):
    """`tree` with `change(x)` for each tensor `x` in it, as `_pytree.tree_map()`, faster (see `_tensors_in()`)."""
    if isinstance(tree, torch.Tensor):
        return change(tree)
    if type(tree) is tuple or type(tree) is list:
        return type(tree)(_map_tensors(change, x) for x in tree)
    if type(tree) is dict:
        return {k: _map_tensors(change, x) for k, x in tree.items()}
    if isinstance(tree, (tuple, list, dict)):
        return _pytree.tree_map(lambda x: change(x) if isinstance(x, torch.Tensor) else x, tree)
    return tree


class _Inputs(_Mode):
    """
    Collects the tensors that a function of PyTorch takes from elsewhere, as from a closure, and that have derivatives: in
    the order in which it first uses them, without those that it makes (or is given in `made`). An alias that `adopt()`
    makes stands for its tensor.
    """

    def __init__(self, made: list):
        super().__init__()
        self.found: list[torch.Tensor] = []
        self.made = {id(x) for x in made}
        self.kept = list(made)  # So that no id of them is taken again while this lives
        self.sources: dict[int, torch.Tensor] = {}  # Of the aliases that `adopt()` made
        # Tensors of transforms that begin inside, such as `torch.vmap()`, are made there
        level = torch._C._functorch.maybe_current_level()
        self.level = -1 if level is None else level

    def add_made(self, tensors: list) -> None:
        self.made.update(map(id, tensors))
        self.kept += tensors

    def adopt(self, x):
        alias = _adopt(x)
        if alias is not x:
            self.sources[id(alias)] = x
            self.kept.append(alias)
        return alias

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        for x in _tensors_in((args, kwargs), []):
            while id(x) in self.sources:
                x = self.sources[id(x)]
            if id(x) in self.made:
                continue
            with torch._C.DisableTorchFunctionSubclass():  # (Else each of these goes through `Array.__torch_function__()`)
                if x.is_floating_point() and torch._C._functorch.maybe_get_level(x) <= self.level and needs_derivatives(x):
                    self.found.append(x)
                    self.made.add(id(x))
        result = func(*args, **kwargs)
        made = _tensors_in(result, [])
        self.made.update(map(id, made))
        self.kept += made
        return result


class _Widest(_Mode):
    """Finds the tensor of the widest floats (the first of them) that the functions of PyTorch get."""

    found: torch.Tensor | None = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        for x in _tensors_in((args, kwargs), []):
            if self.found is None or _width(x) > _width(self.found):
                self.found = x
        return func(*args, **(kwargs or {}))


def widest_tensor_in(f, *args) -> torch.Tensor | None:
    """
    The tensor of the widest floats that `f(*args)` gives the functions of PyTorch, as one that it holds in a closure, also
    if it then raises.
    """
    with _Widest() as widest, contextlib.suppress(Exception):
        f(*args)
    return widest.found


class _Replace(_Mode):
    """Runs a function with other tensors in place of those that `_Inputs` found, also in the aliases of `adopt()`."""

    def __init__(self, old: list[torch.Tensor], new: tuple):
        super().__init__()
        self.new = {id(a): _adopt(b) if isinstance(a, Array) else b for a, b in zip(old, new)}
        self.old = old  # So that their ids stay theirs

    def adopt(self, x):
        return _adopt(self.new.get(id(x), x))

    def __torch_function__(self, func, types, args=(), kwargs=None):
        args, kwargs = _map_tensors(lambda x: self.new.get(id(x), x), (args, kwargs or {}))
        result = func(*args, **kwargs)
        if any(isinstance(x, Array) for x in _tensors_in((args, kwargs), [])):  # As at first, see `Array`
            result = _map_tensors(lambda r: adopt(r) if type(r) is torch.Tensor else r, result)
        return result


class _Root(torch.autograd.Function):
    """
    `value`, a root of `f(root, *inputs)`, with the derivatives that follow from it by the implicit function theorem.
    `solve(b, matrix, transposed)` solves with the Jacobian of `f` by the root there, whose numbers `matrix` holds. The
    derivatives of both modes call this again for the root, and for the linear equations that give its derivatives (which
    are roots too), so that they have derivatives in turn: each order is exact.

    If `given`, `residual` is `f(value, *inputs)` with its graph (outside of PyTorch's transforms): derivatives that no
    derivatives follow then come from it by one linear solve, without running `f` again, in reverse mode through its graph
    and in forward mode from its tangent. Else it is `value`, in the place of one.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(value, matrix, f, solve, given, residual, *inputs):
        return value.clone()

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.f, ctx.solve, ctx.given = inputs[2:5]
        residual = inputs[5:6] if ctx.given else ()  # (Not `value` twice: the vmap rule of PyTorch would fail)
        ctx.save_for_backward(inputs[0], inputs[1], *residual, *inputs[6:])
        ctx.save_for_forward(inputs[0], inputs[1], *residual, *inputs[6:])

    @staticmethod
    def backward(ctx, gradient):  # ty: ignore[incompatible-method-override]  # As PyTorch's examples have it
        f, solve, given = ctx.f, ctx.solve, ctx.given
        value, matrix, *inputs = ctx.saved_tensors
        residual = inputs.pop(0) if given else value
        multipliers = solve(gradient, matrix, True)
        none, by_inputs = (None,) * 6, tuple(range(1, len(inputs) + 1))
        if not torch.is_grad_enabled():
            if given:
                return *none[:5], -multipliers, *none[:1] * len(inputs)
            return *none, *[-g for g in _pull(f, (value, *inputs), multipliers, by_inputs)]
        # Derivatives of these derivatives may follow
        x = _Root.apply(value, matrix, f, solve, given, residual, *inputs)
        if not given:
            multipliers = _Root.apply(multipliers, matrix, _transposed(f), _swap(solve), False, multipliers, gradient, x, *inputs)
            return *none, *[-g for g in _pull(f, (x, *inputs), multipliers, by_inputs)]
        # One run of `f` gives the derivatives by the root and by the inputs, as by aliases of them, on which nothing else
        # depends: so they are partial derivatives, which have derivatives in turn
        aliases = [x.view_as(x), *[p.view_as(p) if p.requires_grad else p for p in inputs]]
        residual = f(*aliases)
        # The residual of J^T m = g at the value of the multipliers, without their derivatives (see `_transposed()`)
        transposed = _grad(residual, aliases[:1], multipliers.detach())[0] - gradient
        multipliers = _Root.apply(multipliers, matrix, _transposed(f), _swap(solve), True, transposed, gradient, x, *inputs)
        return *none, *[-g for g in _grad(residual, aliases[1:], multipliers)]

    @staticmethod
    def jvp(ctx, *tangents):
        f, solve, given = ctx.f, ctx.solve, ctx.given
        value, matrix, *inputs = ctx.saved_tensors
        residual = inputs.pop(0) if given else value
        tangent_of_residual = tangents[5]  # R_p t, if given
        tangents = [torch.zeros_like(x) if t is None else t for x, t in zip(inputs, tangents[6:])]
        if not (torch.is_grad_enabled() and any(x.requires_grad for x in (*inputs, *tangents))):
            # Nothing can take derivatives of these derivatives in reverse mode (forward mode takes those of the steps in
            # `root()`)
            if given:
                return torch.zeros_like(value) if tangent_of_residual is None else solve(-tangent_of_residual, matrix, False)
        x = _Root.apply(value, matrix, f, solve, given, residual, *inputs)
        if not given:  # Within PyTorch's transforms
            change = _jvp(lambda *p: f(x, *p), inputs, tangents)
            d = solve(-change, matrix, False)
            return _Root.apply(d, matrix, _linearized(f), solve, False, d, change, x, *inputs)
        # One run of `f` gives J v + R_p t for any v and t, with derivatives in turn: by the linear function J^T u, R_p^T u of
        # `u`, whose derivatives by `u` it is, at partial derivatives by aliases of the root and inputs (see `backward()`)
        aliases = [_alias(x), *map(_alias, inputs)]
        y = f(*aliases)
        u = torch.zeros_like(y, requires_grad=True)
        products = _grad(y, aliases, u)
        # d from the first run's R_p t, where it has one: the residual of J d + R_p t, a function of (d, x, *p, *t), takes its
        # derivatives, so one pass through `products` gives it
        change = _grad(products[1:], [u], tangents)[0] if tangent_of_residual is None else tangent_of_residual.detach()
        d = solve(-change, matrix, False)
        linearized = _grad(products, [u], [d.detach(), *tangents])[0]  # J d + R_p t at the value of d, as `_tangential(f)`
        return _Root.apply(d, matrix, _tangential(f, len(inputs)), solve, True, linearized, x, *inputs, *tangents)


def _alias(x: torch.Tensor) -> torch.Tensor:
    """`x`, by which derivatives can be taken on their own: a view of it, or without its derivatives if it has none."""
    return x.view_as(x) if x.requires_grad else x.detach().requires_grad_()


def _grad(y, xs, cotangent) -> tuple:
    """
    `torch.autograd.grad()` of `y` (one tensor, or several) by `xs`, with derivatives in turn, and zero by those of `xs` of
    which it has no derivatives.
    """
    ys, cotangents = ([y], [cotangent]) if isinstance(y, torch.Tensor) else (list(y), list(cotangent))
    pairs = [(a, b) for a, b in zip(ys, cotangents) if a.requires_grad]
    wanted = [x for x in xs if x.requires_grad]
    if not pairs or not wanted:
        return tuple(torch.zeros_like(x) for x in xs)
    grads = iter(
        torch.autograd.grad(
            [a for a, _ in pairs], wanted, [b for _, b in pairs], retain_graph=True, create_graph=True, materialize_grads=True
        )
    )
    return tuple(next(grads) if x.requires_grad else torch.zeros_like(x) for x in xs)


def _pull(f, primals, cotangent, argnums):
    """
    The products of `cotangent` with the derivatives of `f` by the `primals` at `argnums`, as by `torch.func.vjp()`, but
    with the backward pass within its transform: a backward pass after one, through a root inside `f`, would start another
    transform with its tensors, which gets the number of the one that ended (PyTorch 2.16: "INTERNAL ASSERT FAILED").
    """

    def product(*primals):
        y = f(*primals)
        if isinstance(y, tuple):
            return sum(torch.sum(a * b) for a, b in zip(y, cotangent))
        return torch.sum(y * cotangent)

    return torch.func.grad(product, argnums=argnums)(*primals)


def _jvp(f, primals, tangents):
    """The derivatives of `f` in the direction of the tangents, by reverse mode twice: `torch.func.jvp()` can't run in
    PyTorch's forward mode (`forward_ad`)."""
    y = f(*primals)
    by_all = tuple(range(len(primals)))
    return _pull(lambda v: _pull(f, primals, v, by_all), (torch.zeros_like(y),), tuple(tangents), 0)


def _transposed(f):
    """The residual of J(x, p)^T m = g, for the derivatives of reverse mode, a function of (m, g, x, *p)."""

    def residual(multipliers, gradient, x, *p):
        return _pull(lambda x: f(x, *p), (x,), multipliers, 0) - gradient

    return residual


def _tangential(f, n: int):
    """The residual of J(x, p) d + R_p(x, p) t = 0, for the derivatives of forward mode, a function of (d, x, *p, *t), with n p."""
    return lambda d, x, *rest: _jvp(f, (x, *rest[:n]), (d, *rest[n:]))


def _linearized(f):
    """The residual of J(x, p) d + change = 0, for the derivatives of forward mode, a function of (d, change, x, *p)."""
    return lambda d, change, x, *p: _jvp(lambda x: f(x, *p), (x,), (d,)) + change


def _swap(solve):
    return lambda b, matrix, transposed: solve(b, matrix, not transposed)


def _forward_levels() -> int:
    """
    The number of levels of derivatives that run now, as `torch.func.jacrev()`, if one is of forward mode, or 0. PyTorch
    gives the derivatives of the forward rule (`jvp()`) of a function of its own no derivatives of higher orders in
    forward mode (PyTorch 2.16: `jacfwd(jacfwd(f))` of such an `f`, even of `sin`, gives 0).
    """
    levels = torch._functorch.pyfunctorch.retrieve_all_functorch_interpreters()
    if not levels:  # Only `forward_ad`, whose first level `_Root.jvp()` makes exact, in each order of reverse mode after it
        return max(torch.autograd.forward_ad._current_level, 0)
    kinds = [level.key() for level in levels]
    forward = kinds.count(torch._C._functorch.TransformType.Jvp) + (torch.autograd.forward_ad._current_level >= 0)
    if not forward:
        return 0
    return forward + kinds.count(torch._C._functorch.TransformType.Grad)


def run_finding_inputs(get_residual, x) -> tuple:
    """
    Run a residual at `x`, and find the tensors that it takes from elsewhere, as from a closure, and that have derivatives
    (see `_dispatch._FirstRun`).
    """
    # `torch.compile()` runs it as it is: PyTorch 2.16 recurses without end where it traces `Array.__torch_function__()`
    # while a mode of functions of PyTorch runs, such as `_Inputs`, and its guards fail on what `_Inputs` collects
    return eagerly(_run_finding_inputs, get_residual, x)


def _run_finding_inputs(get_residual, x) -> tuple:
    x = adopt(x.detach()) if isinstance(x, torch.Tensor) else x
    with _Inputs([x] if isinstance(x, torch.Tensor) else []) as inputs:
        residual = get_residual(x)
    return residual, inputs.found


def root(first, value, matrix, solve) -> Array:
    """See `_dispatch.root()`, whose first run of the residual is `first`."""
    return eagerly(_root, first, value, matrix, solve)  # As `run_finding_inputs()`


def _root(first, value, matrix, solve) -> Array:
    get_residual, found = first.get_residual, first.found
    value = adopt(value.detach())
    if value.device.type != "cpu" and not _is_captured(value):
        # While a CUDA graph is captured, the equations are solved on the card, but cuSOLVER can't start then. So it starts
        # here, in the call before, which takes the root from numbers.
        torch.linalg.inv_ex(torch.eye(1, device=value.device))
    residual = first.residual.as_subclass(torch.Tensor)

    def f(x, *p):
        with _Replace(found, p):
            return get_residual(adopt(x)).as_subclass(torch.Tensor)

    matrix = torch.zeros(0) if matrix is None else matrix.detach()
    # Outside of PyTorch's transforms, first derivatives come from the first run (see `_Root`)
    plain = torch._C._functorch.maybe_current_level() is None
    given = plain and needs_derivatives(residual) and residual.shape == value.shape
    x = adopt(_Root.apply(value, matrix, f, solve, given, residual if given else value, *found))
    # Newton steps with a fixed Jacobian, of which each makes one more order exact, for PyTorch's forward mode (see above)
    for _ in range(_forward_levels()):
        residual = get_residual(x)
        x = x - solve(residual - residual.detach(), matrix, False)
    return x


def solver_of_sparse(rows, columns, entries, like):
    """
    `solve(b, matrix, transposed)` for `root()`, with a sparse matrix of numbers, factorized once; in a batch of
    `torch.vmap()` whose cases have entries of their own, once for each case.
    """
    if isinstance(entries, torch.Tensor) and _in_vmap(entries):  # Then `matrix` holds them too, see `_solver_of_cases()`
        return _solver_of_cases(rows, columns, entries, like)
    get_factors = functools.cache(lambda _: factorize(rows, columns, entries if isinstance(entries, np.ndarray) else get_value(entries)))
    if any(x.device.type != "cpu" and needs_derivatives(x) for x in _tensors_in(like, [])):  # As in `solve_sparse()`
        with contextlib.suppress(ValueError):
            get_factors(None)
    return lambda b, matrix, transposed: adopt(_Solve.apply(b, None, get_factors, "T" if transposed else "N"))


def _solver_of_cases(rows, columns, entries: torch.Tensor, like):
    """
    `solver_of_sparse()` for entries of each case of a batch of `torch.vmap()`, whose matrices it factorizes once each. The
    solve takes the entries from `matrix`, not from here: a derivative of `root()` may run outside of this batch, as in
    `torch.func.grad()` of a `torch.vmap()`, where PyTorch gives it those that it saved, in a batch of its own.
    """
    factors = {}  # By the entries

    def get_factors(numbers: np.ndarray):
        key = numbers.tobytes()
        if key not in factors:
            factors[key] = factorize(rows, columns, numbers)
        return factors[key]

    if any(x.device.type != "cpu" and needs_derivatives(x) for x in _tensors_in(like, [])):  # As in `solve_sparse()`
        cases = read_cases(entries)
        with contextlib.suppress(ValueError):
            for case in () if cases is None else cases:  # (None while a CUDA graph is captured)
                get_factors(np.asarray(case, float))
    return lambda b, matrix, transposed: adopt(_Solve.apply(b, matrix, get_factors, "T" if transposed else "N"))


def solve_sparse(rows, columns, entries, b: torch.Tensor) -> Array:
    get_factors = functools.cache(lambda _: factorize(rows, columns, entries))
    if b.device.type != "cpu" and needs_derivatives(b):
        # `backward()` runs in a thread of PyTorch's own there. SciPy never frees factors that another thread made than the
        # one that drops them, and Python then ends with exit code 120 (https://github.com/scipy/scipy/issues/15921)
        with contextlib.suppress(ValueError):  # Who needs the derivatives gets this error
            get_factors(None)
    return adopt(_Solve.apply(b, None, get_factors, "N"))


def call_later(f, shapes: tuple, inputs: list) -> tuple:
    inputs = [x if isinstance(x, torch.Tensor) else np.asarray(x, float) for x in inputs]
    tensors = [x for x in inputs if isinstance(x, torch.Tensor)]
    is_captured = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing() or any(map(_is_captured, tensors))
    if not is_captured and any(map(_in_vmap, tensors)):  # Each case with its numbers
        inputs = [x.detach() if isinstance(x, torch.Tensor) else x for x in inputs]
        return tuple(adopt(x) for x in _ForEachCase.apply(f, shapes, *inputs))
    if is_captured or any(map(is_symbolic, tensors)):
        raise NotImplementedError(
            "This step needs the values of its inputs, as a solver does, which nobody can read while a CUDA graph is "
            "captured. Call it outside of the graph."
        )
    results = f(*[np.asarray(get_value(x), float) if isinstance(x, torch.Tensor) else x for x in inputs])
    return tuple(convert_like(np.asarray(r, float), inputs) for r in results)


class _ForEachCase(torch.autograd.Function):
    """
    The results of `f(*values)`, arrays of the `shapes`, for the values of the inputs, without derivatives (see
    `call_later()`). In a batch of `torch.vmap()`, `f` runs for each case, one after the other, with its numbers, as in a
    loop, and the results are stacked; in batches of batches, for each case of each. An error of `f` stays that error, with
    a note of the case.
    """

    @staticmethod
    def forward(f, shapes, *inputs):
        results = [np.asarray(r, float) for r in f(*[np.asarray(_read_value(x), float) if isinstance(x, torch.Tensor) else x for x in inputs])]
        if [r.shape for r in results] != [tuple(s) for s in shapes]:  # As JAX checks them
            raise ValueError(f"`call_later()`: results of the shapes {[r.shape for r in results]}, not {list(shapes)}.")
        return tuple(convert_like(r, inputs).as_subclass(torch.Tensor) for r in results)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.mark_non_differentiable(*output)

    @staticmethod
    def vmap(info, in_dims, f, shapes, *inputs):  # ty: ignore[incompatible-method-override]  # As PyTorch's examples have it
        cases = []
        for i in range(info.batch_size):
            try:
                cases.append(_ForEachCase.apply(f, shapes, *[x if d is None else x.select(d, i) for x, d in zip(inputs, in_dims[2:])]))
            except Exception as error:
                error.add_note(
                    f"In case {i} of the {info.batch_size} that `torch.vmap()` ran together: its whole batch, or one chunk with "
                    "`chunk_size=`."
                )
                raise
        if not cases:  # An empty batch
            return tuple(convert_like(np.zeros((0, *s)), inputs).as_subclass(torch.Tensor) for s in shapes), (0,) * len(shapes)
        return tuple(torch.stack(results) for results in zip(*cases)), (0,) * len(shapes)


def convert_like(x, like) -> Array:
    return adopt(_tensor(x, _find(like)).clone())  # The user's own, who may write to it


def _find(x):
    """
    Return a tensor in `x`, if possible one of floats, else one that knows the precision of the floats that it was made
    from: its device and its precision count for all constants.
    """
    if isinstance(x, torch.Tensor):
        return x
    found = None
    if isinstance(x, (list, tuple)):
        for i in x:
            tensor = _find(i)
            if tensor is not None and tensor.is_floating_point():
                return tensor
            if tensor is not None and (found is None or (_get_precision(found) is None and _get_precision(tensor))):
                found = tensor
    return found


def _get_precision(x) -> torch.dtype | None:
    if x is None or x.is_floating_point():
        return x if x is None else x.dtype
    return getattr(x, "precision", None)


def _tensor(x, like: torch.Tensor):
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (list, tuple)) and _find(x) is not None:
        return torch.stack(torch.broadcast_tensors(*[_tensor(i, like) for i in x]))
    x = np.asarray(x)
    if _compiling():  # It can't trace `x.dtype` of an array of NumPy
        x = torch.as_tensor(x, device=like.device)
        return x.to(_get_precision(like) or x.dtype) if x.is_floating_point() else x
    return _constant(x, like.device, _get_precision(like) if x.dtype.kind == "f" else None)


def _promote(tensors):
    """Convert all to the most general type among them. PyTorch does that for elementwise operations only."""
    dtype = functools.reduce(torch.promote_types, [t.dtype for t in tensors])
    return [t.to(dtype) for t in tensors]


def _convert(x, dtype):
    if dtype is None or np.dtype(dtype).kind == "f" and x.is_floating_point():
        return x
    kinds = {"f": _get_precision(x) or torch.float64, "i": torch.int64, "b": torch.bool}
    return x.to(kinds[np.dtype(dtype).kind])


# The sums of the means
_MEANS: dict[Callable, Callable] = {torch.mean: torch.sum, torch.nanmean: torch.nansum}


def _reduction(function: Callable, start: float | None = None, combine: Callable | None = None) -> Callable:
    """
    NumPy's reduction by `function`, with NumPy's arguments. Those that take `initial` combine it with the result by
    `combine`; `start` is the result of no elements, for `where`.
    """

    def reduce(a, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=True):
        if out is not None:
            raise TypeError("NumPy's functions cannot write the result of a tensor into `out=`. Use what they return.")
        if initial is not None and combine is None:
            raise TypeError("This function of NumPy takes no `initial=`.")
        if a.dtype == torch.bool and function not in (torch.any, torch.all, torch.amax, torch.amin):  # As NumPy
            a = a.long()
        a = _convert(a, float if dtype is None and function in _MEANS and not a.is_floating_point() else dtype)
        if where is not True:
            mask = torch.broadcast_to(_tensor(where, a).bool(), a.shape)
            if function in _MEANS:  # The sum of the elements taken, by their number (for `nanmean`, those not NaN)
                total = _reduction(_MEANS[function])(torch.where(mask, a, 0), axis, None, None, keepdims)
                taken = mask & ~a.isnan() if function is torch.nanmean else mask
                return total / _reduction(torch.sum)(taken, axis, None, None, keepdims)
            if start is None and initial is None:  # As NumPy
                raise ValueError("A maximum or minimum with `where=` needs `initial=`.")
            a = torch.where(mask, a, _tensor(initial if start is None else start, a))
        if axis is None:
            result = function(a)
            result = result.reshape([1] * a.ndim) if keepdims else result
        elif axis == ():
            result = function(a[None], 0)
        else:
            result = function(a, axis, keepdim=keepdims)
        return result if initial is None or combine is None else combine(result, _tensor(initial, result))

    return reduce


def _without_dtype(reduce: Callable) -> Callable:
    """The reductions of NumPy that take no `dtype`, as by position."""
    return lambda a, axis=None, out=None, keepdims=False, initial=None, where=True: reduce(
        a, axis, None, out, keepdims, initial, where
    )


def _cumprod(x, axis):
    if not x.is_floating_point():
        return torch.cumprod(x, axis)
    # PyTorch's own reads whether a factor is zero, for its derivatives, so no CUDA graph can be captured with them. And if
    # one is, derivatives of those in forward mode are wrong without an error (in 2.16, see
    # https://github.com/pytorch/pytorch/issues/196701). So multiply each element with the product of those before it: of
    # one, then two, then four, ...
    n, k = x.shape[axis], 1
    if n < 2:
        return x.clone()  # Not `x` itself, which others may write to
    while k < n:
        x = torch.cat([x.narrow(axis, 0, k), x.narrow(axis, k, n - k) * x.narrow(axis, 0, n - k)], axis)
        k *= 2
    return x


def _prod(x, axis=None, keepdim=False):
    if _is_captured(x) and x.is_floating_point() and x.numel() > 0:  # Its derivatives read whether a factor is zero
        if axis is None or x.ndim == 0:
            x, axis = x.reshape(-1), 0
        for i in reversed(_axes(axis, x.ndim)):
            last = _cumprod(x, i).narrow(i, -1, 1)
            x = last if keepdim else last.squeeze(i)
        return x
    if axis is None:
        return torch.prod(x)
    for i in reversed(_axes(axis, x.ndim)):
        x = torch.prod(x, i, keepdim)
    return x


def _axes(axis, ndim: int) -> list[int]:
    """The axes `axis` (one or several) of an array of `ndim` axes, from 0 up, each once: in Python, untraced."""
    return sorted({int(i) % max(ndim, 1) for i in ((axis,) if isinstance(axis, (int, np.integer)) else axis)})


def _along_axis(function, default=-1):
    """Without an axis, these functions of NumPy take the elements of an array as one vector."""

    def apply(a, axis=default):
        if axis is None or a.ndim == 0:
            a, axis = a.reshape(-1), 0
        return function(a, axis)

    return apply


def _join(function):
    def join(arrays, axis=0):
        if axis is None:  # Of `np.concatenate()`
            arrays, axis = [x.reshape(-1) for x in arrays], 0
        return function(_promote(arrays), axis)

    return join


def _interp(x, xp, fp, left=None, right=None, period=None):
    x, xp, fp = _promote([x, xp, fp])
    # PyTorch takes an index of no axes by its value, which `torch.vmap()` does not have under derivatives
    shape, x = x.shape, x.reshape(-1)
    if period is not None:
        left = right = None  # As in NumPy
        x, xp = x % period, xp % period
        order = torch.argsort(xp)
        xp, fp = xp[order], fp[order]
        xp = torch.cat([xp[-1:] - period, xp, xp[:1] + period])
        fp = torch.cat([fp[-1:], fp, fp[:1]])
    i = torch.clamp(
        torch.searchsorted(
            xp.detach().contiguous(), x.detach().contiguous(), right=True
        )
        - 1,
        0,
        len(xp) - 2,
    )
    # A segment of zero length is met at its own x, where NumPy gives its later point's value, or beyond an end, where
    # NumPy holds the end's value
    run = xp[i + 1] - xp[i]
    is_vertical = run == 0
    slope = (fp[i + 1] - fp[i]) / torch.where(is_vertical, 1, run)
    y = torch.where(
        is_vertical,
        torch.where(x >= xp[i + 1], fp[i + 1], fp[i]),
        fp[i] + slope * (torch.clamp(x, xp[0], xp[-1]) - xp[i]),
    )
    y = y if left is None else torch.where(x < xp[0], left, y)
    y = y if right is None else torch.where(x > xp[-1], right, y)
    return y.reshape(shape)


def _transpose(x, axes=None):
    return torch.permute(x, axes or tuple(range(x.ndim))[::-1])


def _reshape(x, shape, order="C"):
    shape = (operator.index(shape),) if isinstance(shape, (int, np.integer)) else tuple(int(i) for i in shape)
    if order != "F":
        return x.reshape(shape)
    return _transpose(_transpose(x).reshape(shape[::-1]))


def _unique(x, return_inverse=False):
    values, inverse = torch.unique(x.detach(), return_inverse=True)
    # `torch.unique` has no gradient, so take each value from `x` itself
    first = torch.stack(
        [torch.nonzero(inverse.reshape(-1) == i)[0, 0] for i in range(len(values))]
    )
    values = x.reshape(-1)[first]
    return (values, inverse) if return_inverse else values


def _power(x1: torch.Tensor, x2) -> torch.Tensor:
    """
    `np.power()`: a number as the exponent stays a number, as in `x ** 2`, whose derivatives have no term by the exponent.
    (As a tensor, PyTorch 2.16 gives NaN for derivatives in forward mode of a gradient where `x <= 0`: of an integer without
    axes under `torch.vmap()`, and of a float at 0, as in the Lagrangian of an `Opti` with `(x - p) ** 2`.) Integers to
    negative integer powers raise, as in NumPy (PyTorch gives `1 // x`).
    """
    if isinstance(x2, (int, float, np.number)) or isinstance(x2, np.ndarray) and x2.ndim == 0:
        x2 = x2.item() if isinstance(x2, (np.ndarray, np.number)) else x2
        is_negative = isinstance(x2, int) and x2 < 0
    else:
        x2 = _tensor(x2, x1)
        is_negative = not x2.is_floating_point() and not x1.is_floating_point() and bool((x2 < 0).any())
    if is_negative and not x1.is_floating_point():
        raise ValueError("Integers to negative integer powers are not allowed.")
    return torch.pow(x1, x2)


def _cross(a, b, axisa=-1, axisb=-1, axisc=-1, axis=None):
    if axis is not None:
        axisa = axisb = axisc = axis
    a, b = torch.broadcast_tensors(a.movedim(axisa, -1), b.movedim(axisb, -1))
    return torch.linalg.cross(a, b, dim=-1).movedim(-1, axisc)


def _norm(x, ord=None, axis=None, keepdims=False):
    return torch.linalg.norm(_convert(x, float), ord=ord, dim=axis, keepdim=keepdims)


def _split(ary, indices_or_sections, axis=0, split=np.split):
    pieces = split(np.arange(ary.shape[axis]), indices_or_sections)
    return list(torch.split(ary, [len(piece) for piece in pieces], axis))


def _quantile(a, q, axis=None, *, keepdims=False, function=torch.quantile):
    a = _convert(a, float)  # Integers too, as NumPy
    q = q.to(a) if isinstance(q, torch.Tensor) else _constant(np.asarray(q, dtype=float), a.device, a.dtype)
    axes = None if axis is None else _axes(axis, a.ndim)
    if axes is None or len(axes) == 1:
        return function(a, q, None if axes is None else axes[0], keepdims)
    # Several axes, which PyTorch does not take: move them to the end, as one
    kept = [i for i in range(a.ndim) if i not in axes]
    result = function(a.permute(*kept, *axes).reshape(*[a.shape[i] for i in kept], -1), q, -1)
    if keepdims:
        result = result.reshape(*q.shape, *[1 if i in axes else n for i, n in enumerate(a.shape)])
    return result


def _isclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
    return torch.isclose(a, b, float(rtol), float(atol), bool(equal_nan))


def _vector_norm(x, *, axis=None, keepdims=False, ord=2):
    return torch.linalg.vector_norm(_convert(x, float), ord=ord, dim=axis, keepdim=keepdims)


def _solve(a, b):
    """
    Only a 1D array `b` is a vector, as in NumPy. PyTorch takes a matrix as several vectors if `a` has three dimensions.

    A singular matrix is an error, but where `a` has no values, the result is not finite, as in JAX: in a batch of
    `torch.vmap()`, a formula can solve a case that it then does not use. (There, a matrix with NaN is an error on ARM
    processors and GPUs, and not on others.)
    """
    if b.ndim == 1:
        return _solve(a, b[:, None])[..., 0]
    if not _is_captured(a):
        b = b.expand(torch.broadcast_shapes(a.shape[:-2], b.shape[:-2]) + b.shape[-2:])
        if _may_factor_wrongly(a, b):
            return _solve_by_factors(a[(None,) * (b.ndim - a.ndim)], b, not is_symbolic(a))
        return torch.linalg.solve_ex(a, b, check_errors=not is_symbolic(a))[0]
    # PyTorch reads whether `a` is singular, here or in the derivatives, and none of its functions leaves that out in all of
    # them but the inverse. With this step of refinement, the result is as accurate as that of `torch.linalg.solve()` (in
    # single precision, up to a condition number of about 1e5), and its derivatives of any order are exact.
    inverse = _inv(a)
    x = inverse @ b
    return x + inverse @ (b - a @ x)


def _inv(a):
    if _may_factor_wrongly(a):
        return _solve_by_factors(a, _identity(a), not is_symbolic(a))
    return torch.linalg.inv_ex(a, check_errors=not is_symbolic(a))[0]


def _slogdet(a):
    if not _may_factor_wrongly(a):
        return torch.linalg.slogdet(a)
    levels = _forward_levels()
    lu, pivots = _Factors.apply(a.detach(), False)
    sign, logabsdet = _LogDeterminant.apply(a.detach() if levels else a, lu, pivots)
    if levels:  # Its derivatives from the series of log(det(I + E)), E = a0^-1 (a - a0) = 0, as many orders as there are levels
        change = _lu_solve(lu, pivots, a - a.detach(), False)
        power = change
        for k in range(1, levels + 1):
            power = power if k == 1 else power @ change
            logabsdet = logabsdet + ((-1) ** (k + 1) / k * power.diagonal(0, -2, -1).sum(-1)).real
    return torch.return_types.linalg_slogdet((adopt(sign), adopt(logabsdet)))  # ty: ignore[missing-attribute]  # It has, at run time


def _det(a):
    # Where it takes `_slogdet()`, the gradient at a singular matrix is not finite (PyTorch's own, from the adjugate, is)
    if _may_factor_wrongly(a):
        sign, logabsdet = _slogdet(a)
        return sign * torch.exp(logabsdet)
    return torch.linalg.det(a)


def _cond(x, p=None):
    if p in (None, 2, -2) or not _may_factor_wrongly(x):
        return torch.linalg.cond(x, p)
    inverse = _solve_by_factors(x, _identity(x), False)  # (PyTorch's own `cond()` takes the inverse)
    value = torch.linalg.matrix_norm(x, p) * torch.linalg.matrix_norm(inverse, p)
    return torch.where(torch.isfinite(inverse).all((-2, -1)), value, torch.inf)  # A singular matrix's, as in PyTorch and NumPy


def _may_factor_wrongly(a, *others) -> bool:
    """
    Whether PyTorch's LU factors of `a` can be wrong without an error: of matrices of 128 rows or more on a processor with
    several threads, in a batch, or where a batch can come, in a transform or with derivatives (whose formulas, as those of
    `torch.func.jacrev()`, can factor a batch). Once `torch.set_num_threads()` has been called, with any number (so never in
    AeroSandbox), MKL's `getrf` runs with several threads on each thread of the batch's loop in PyTorch 2.0 to 2.16: for
    matrices of 150 rows or more, the factors, and so the solution, the inverse and the determinant, come out wrong, or the
    solve raises, or it hangs (https://github.com/pytorch/pytorch/issues/142815). A single matrix is right, and so is
    `lu_solve()` of a batch with right factors. This can go once AeroSandbox needs a PyTorch that is repaired
    (pytorch/pytorch#204649, not merged in January 2027).
    """
    if torch.get_num_threads() == 1 or not torch.backends.mkl.is_available():
        return False
    with torch._C.DisableTorchFunctionSubclass():  # (Else each attribute goes through `Array.__torch_function__()`)
        return (
            a.shape[-1] >= 128
            and a.device.type == "cpu"
            and not _compiling()
            and any(x.ndim > 2 or needs_derivatives(x) or _in_vmap(x) for x in (a, *others))
        )


def _solve_by_factors(a, b, check_errors: bool):
    """`torch.linalg.solve(a, b)`, for `a` and `b` of the same number of dimensions (see `_may_factor_wrongly()`)."""
    lu, pivots = _Factors.apply(a.detach(), check_errors)
    x = _SolveByFactors.apply(a, b, lu, pivots, False)
    # Newton steps with the factors as numbers, of which each makes one more order exact, as in `root()`: PyTorch gives
    # `jvp()` no derivatives in forward mode
    for _ in range(_forward_levels()):
        residual = a @ x - b
        x = x - _lu_solve(lu, pivots, residual - residual.detach(), False)
    return adopt(x)


def _identity(a):
    return torch.eye(a.shape[-1], dtype=a.dtype, device=a.device).expand(a.shape)


def _lu_solve(lu, pivots, b, adjoint: bool):
    batch = torch.broadcast_shapes(lu.shape[:-2], b.shape[:-2])
    lu, pivots, b = lu.expand(batch + lu.shape[-2:]), pivots.expand(batch + pivots.shape[-1:]), b.expand(batch + b.shape[-2:])
    return torch.linalg.lu_solve(lu, pivots, b, adjoint=adjoint)


def _to_front(x, d):
    return x.unsqueeze(0) if d is None else x.movedim(d, 0)


class _Factors(torch.autograd.Function):
    """
    The LU factors of `a`, without derivatives, one matrix after the other, also in a batch of `torch.vmap()` (see
    `_may_factor_wrongly()`).
    """

    @staticmethod
    def forward(a, check_errors):
        with torch._C.DisableTorchFunctionSubclass():
            if a.ndim == 2 or not a.numel():
                return torch.linalg.lu_factor_ex(a, check_errors=check_errors)[:2]
            each = [torch.linalg.lu_factor_ex(m, check_errors=check_errors)[:2] for m in a.reshape(-1, *a.shape[-2:])]
            return torch.stack([lu for lu, _ in each]).reshape(a.shape), torch.stack([p for _, p in each]).reshape(a.shape[:-1])

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.mark_non_differentiable(*output)

    @staticmethod
    def vmap(info, in_dims, a, check_errors):  # ty: ignore[incompatible-method-override]  # As PyTorch's examples have it
        return _Factors.apply(a.movedim(in_dims[0], 0), check_errors), (0, 0)


class _SolveByFactors(torch.autograd.Function):
    """
    x = a^-1 b, or a^-T b if `adjoint`, by one `lu_solve()` of a batch with the factors `lu` and `pivots` of `a` (see
    `_may_factor_wrongly()`). `a` and `b` have the same number of dimensions, and their batches broadcast. Its derivatives
    come from itself with the same factors, in each transform of `torch.func`, of any order in reverse mode;
    `_solve_by_factors()` makes those of forward mode exact.
    """

    @staticmethod
    def forward(a, b, lu, pivots, adjoint):
        with torch._C.DisableTorchFunctionSubclass():
            return _lu_solve(lu, pivots, b, adjoint)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.adjoint = inputs[4]
        ctx.save_for_backward(inputs[0], output, *inputs[2:4])
        ctx.save_for_forward(inputs[0], output, *inputs[2:4])

    @staticmethod
    def backward(ctx, gradient):  # ty: ignore[incompatible-method-override]  # As PyTorch's examples have it
        a, x, lu, pivots = ctx.saved_tensors
        gradient_of_b = _SolveByFactors.apply(a, gradient, lu, pivots, not ctx.adjoint)
        gradient_of_a = None
        if ctx.needs_input_grad[0]:
            gradient_of_a = -(x @ gradient_of_b.mH if ctx.adjoint else gradient_of_b @ x.mH).sum_to_size(a.shape)
        return gradient_of_a, gradient_of_b, None, None, None

    @staticmethod
    def jvp(ctx, tangent_of_a, tangent_of_b, *_):  # ty: ignore[incompatible-method-override]  # As PyTorch's examples have it
        a, x, lu, pivots = ctx.saved_tensors
        change = 0 if tangent_of_a is None else -((tangent_of_a.mH if ctx.adjoint else tangent_of_a) @ x)
        return _SolveByFactors.apply(a, change if tangent_of_b is None else change + tangent_of_b, lu, pivots, ctx.adjoint)

    @staticmethod
    def vmap(info, in_dims, a, b, lu, pivots, adjoint):  # ty: ignore[incompatible-method-override]  # As PyTorch's examples have it
        # What has no batch gets an axis of one: its batch broadcasts
        return _SolveByFactors.apply(*map(_to_front, (a, b, lu, pivots), in_dims[:4]), adjoint), 0


class _LogDeterminant(torch.autograd.Function):
    """`torch.linalg.slogdet(a)` from the factors `lu` and `pivots` of `a` (see `_SolveByFactors`)."""

    @staticmethod
    def forward(a, lu, pivots):
        with torch._C.DisableTorchFunctionSubclass():
            diagonal = lu.diagonal(0, -2, -1)
            swaps = (pivots != torch.arange(1, a.shape[-1] + 1, dtype=pivots.dtype)).sum(-1)
            sign = torch.sgn(diagonal).prod(-1) * (1 - 2 * (swaps % 2)).to(a.dtype)
            return sign, diagonal.abs().log().sum(-1)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.mark_non_differentiable(output[0])
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def backward(ctx, _, gradient):  # ty: ignore[incompatible-method-override]  # As PyTorch's examples have it
        a, lu, pivots = ctx.saved_tensors
        return gradient[..., None, None] * _SolveByFactors.apply(a, _identity(a), lu, pivots, True), None, None

    @staticmethod
    def jvp(ctx, tangent, *_):  # ty: ignore[incompatible-method-override]  # As PyTorch's examples have it
        a, lu, pivots = ctx.saved_tensors
        return None, _SolveByFactors.apply(a, tangent, lu, pivots, False).diagonal(0, -2, -1).sum(-1).real

    @staticmethod
    def vmap(info, in_dims, a, lu, pivots):  # ty: ignore[incompatible-method-override]  # As PyTorch's examples have it
        return _LogDeterminant.apply(*map(_to_front, (a, lu, pivots), in_dims)), (0, 0)


def _svd(a, full_matrices=True, compute_uv=True):
    return torch.linalg.svd(a, full_matrices) if compute_uv else torch.linalg.svdvals(a)


def _searchsorted(a, v, side="left"):
    a, v = _promote([a.detach().contiguous(), v.detach().contiguous()])
    return torch.searchsorted(a, v, side=side)


def _take(a, indices, axis=None, **kwargs):
    if kwargs or not lacks_values(indices):
        return _move(np.take, a, indices, axis, **kwargs)
    if axis is None:
        a, axis = a.reshape(-1), 0
    return _getitem(a, (slice(None),) * (axis % a.ndim) + (indices,))


def _take_along_axis(arr, indices, axis=-1):
    if not lacks_values(indices):
        return _move(np.take_along_axis, arr, indices, axis)
    return torch.take_along_dim(arr, indices, axis)


def _put_item(x, new, i):
    x = adopt(x.clone())
    x[i] = new
    return x


# NumPy's functions come from these tables, or from the formulas in `_unsolved.py`. No others go to the functions of PyTorch
# with the same name: some do something else, such as `torch.split()`.
def _take_from_torch(names: str) -> dict:
    return {name: operator.attrgetter(name)(torch) for name in names.split()}


# Those of one array. Their other arguments are shapes, axes, or options.
_OF_ONE_ARRAY = dict(
    power=_power,  # (Its exponent is converted there)
    array=lambda a, dtype=None: _convert(a, dtype).clone(),
    asarray=lambda a, dtype=None: _convert(a, dtype),
    asanyarray=lambda a: a,
    astype=lambda x, dtype, /, *, copy=True, device=None: x.to(
        dtype if isinstance(dtype, torch.dtype) else torch.from_numpy(np.empty(0, dtype)).dtype
    ),
    copy=lambda a: a.clone(),
    positive=lambda x: x.clone(),
    conjugate=lambda x: x.clone(),
    real=lambda val: val,
    zeros_like=lambda a, dtype=None: _convert(torch.zeros_like(a), dtype),
    ones_like=lambda a, dtype=None: _convert(torch.ones_like(a), dtype),
    put_item=_put_item,
    # Shapes. For some, NumPy finds the new one, with an array that needs no memory
    shape=lambda a: tuple(a.shape),
    ndim=lambda a: a.ndim,
    size=lambda a, axis=None: a.numel() if axis is None else a.shape[axis],
    isscalar=lambda element: element.ndim == 0,
    reshape=_reshape,
    ravel=lambda a, order="C": _reshape(a, -1, order),
    expand_dims=lambda a, axis: a.reshape(
        np.expand_dims(np.broadcast_to(0, a.shape), axis).shape
    ),
    squeeze=lambda a, axis=None: a.reshape(
        np.squeeze(np.broadcast_to(0, a.shape), axis).shape
    ),
    transpose=_transpose,
    matrix_transpose=lambda x: x.mT,
    moveaxis=lambda a, source, destination: torch.movedim(  # ty: ignore[no-matching-overload]  # Both ints, or both tuples
        a, *[operator.index(i) if isinstance(i, (int, np.integer)) else tuple(i) for i in (source, destination)]
    ),
    broadcast_to=lambda array, shape: torch.broadcast_to(
        array, (operator.index(shape),) if isinstance(shape, (int, np.integer)) else tuple(shape)
    ),
    unstack=lambda x, *, axis=0: torch.unbind(x, axis),
    split=_split,
    array_split=functools.partial(_split, split=np.array_split),
    hsplit=lambda ary, *args: _split(ary, *args, axis=min(ary.ndim - 1, 1)),
    vsplit=_split,
    dsplit=functools.partial(_split, axis=2),
    # Reductions
    sum=_reduction(torch.sum, 0, torch.add),
    mean=_reduction(torch.mean),
    nanmean=_reduction(torch.nanmean),
    nansum=_reduction(torch.nansum, 0, torch.add),
    prod=_reduction(_prod, 1, torch.mul),
    any=_without_dtype(_reduction(torch.any, False)),
    all=_without_dtype(_reduction(torch.all, True)),
    max=_without_dtype(_reduction(torch.amax, None, torch.maximum)),
    amax=_without_dtype(_reduction(torch.amax, None, torch.maximum)),
    min=_without_dtype(_reduction(torch.amin, None, torch.minimum)),
    amin=_without_dtype(_reduction(torch.amin, None, torch.minimum)),
    argmax=lambda a, axis=None, *, keepdims=False: torch.argmax(a, axis, keepdims),
    argmin=lambda a, axis=None, *, keepdims=False: torch.argmin(a, axis, keepdims),
    cumsum=_along_axis(torch.cumsum, default=None),
    cumprod=_along_axis(_cumprod, default=None),
    sort=_along_axis(lambda a, axis: torch.sort(a, dim=axis).values),
    argsort=_along_axis(lambda a, axis: torch.argsort(a, dim=axis, stable=True)),
    quantile=_quantile,
    percentile=lambda a, q, axis=None, *, keepdims=False: _quantile(
        a, np.divide(q, 100), axis, keepdims=keepdims
    ),
    median=lambda a, axis=None, *, keepdims=False: _quantile(
        a, 0.5, axis, keepdims=keepdims
    ),
    nanquantile=functools.partial(_quantile, function=torch.nanquantile),
    nanpercentile=lambda a, q, axis=None, *, keepdims=False: _quantile(
        a, np.divide(q, 100), axis, keepdims=keepdims, function=torch.nanquantile
    ),
    nanmedian=lambda a, axis=None, *, keepdims=False: _quantile(
        a, 0.5, axis, keepdims=keepdims, function=torch.nanquantile
    ),
    # Elements
    fabs=torch.abs,
    round=lambda a, decimals=0: torch.round(a, decimals=decimals),
    around=lambda a, decimals=0: torch.round(a, decimals=decimals),
    rint=torch.round,
    sign=lambda x: torch.where(torch.isnan(x), x, torch.sign(x)),
    degrees=torch.rad2deg,
    radians=torch.deg2rad,
    cbrt=lambda x: torch.sign(x) * torch.abs(x) ** (1 / 3),
    invert=torch.bitwise_not,
    nan_to_num=lambda x, copy=True, nan=0.0, posinf=None, neginf=None: torch.nan_to_num(
        x, nan, posinf, neginf
    ),
    nonzero=lambda a: torch.nonzero(a, as_tuple=True),
    flatnonzero=lambda a: torch.nonzero(a.reshape(-1))[:, 0],
    unique=_unique,
    take=_take,
    take_along_axis=_take_along_axis,
    **{
        "linalg.norm": _norm,
        "linalg.vector_norm": _vector_norm,
        "linalg.pinv": lambda a, rcond=None: torch.linalg.pinv(a, rtol=rcond),
        "linalg.svd": _svd,
        "linalg.inv": _inv,
        "linalg.det": _det,
        "linalg.slogdet": _slogdet,
        "linalg.matrix_power": lambda a, n: torch.linalg.matrix_power(_inv(a) if n < 0 else a, abs(n)),
        "linalg.cond": _cond,
        "linalg.cholesky": lambda a, *, upper=False: torch.linalg.cholesky_ex(
            a, upper=upper, check_errors=not _is_captured(a)
        )[0],
    },
    **_take_from_torch(
        "absolute arccos arccosh arcsin arcsinh arctan arctanh argwhere atleast_1d atleast_2d atleast_3d ceil cos cosh "
        "deg2rad exp exp2 expm1 fix floor isfinite isinf isnan log log10 log1p log2 logical_not negative rad2deg reciprocal "
        "signbit sin sinc sinh sqrt square swapaxes tan tanh trunc linalg.eigh "
        "linalg.eigvals linalg.eigvalsh linalg.matrix_rank linalg.qr "
        "linalg.svdvals"
    ),
    **{
        name: functools.partial(_move, getattr(np, name))
        for name in (
            "delete diag diagflat diagonal flip fliplr flipud repeat resize roll rollaxis rot90 tile tril triu".split()
        )
    },
)
# Those of several arrays
_OF_ARRAYS = dict(
    full=lambda shape, fill_value: (
        fill_value
        * torch.ones(shape.tolist(), dtype=fill_value.dtype, device=fill_value.device)
    ),
    broadcast_arrays=torch.broadcast_tensors,
    concatenate=_join(torch.cat),
    stack=_join(
        lambda arrays, axis: torch.stack(torch.broadcast_tensors(*arrays), axis)
    ),
    hstack=lambda tup: torch.hstack(_promote(tup)),
    vstack=lambda tup: torch.vstack(_promote(tup)),
    dstack=lambda tup: torch.dstack(_promote(tup)),
    column_stack=lambda tup: torch.column_stack(_promote(tup)),
    # Elements
    clip=lambda a, a_min=None, a_max=None, *, min=None, max=None: torch.clamp(
        a, a_min if min is None else min, a_max if max is None else max
    ),
    equal=torch.eq,
    where=lambda condition, *xy: torch.where(condition.bool(), *xy),
    interp=_interp,
    searchsorted=_searchsorted,
    isclose=_isclose,
    allclose=lambda *args, **kwargs: _isclose(*args, **kwargs).all(),
    cross=_cross,
    **{
        "linalg.solve": _solve,
        "linalg.lstsq": lambda a, b, rcond=None: (
            torch.linalg.pinv(a, rtol=rcond) @ b,
            None,
            None,
            None,
        ),
    },
    **_take_from_torch(
        "add arctan2 bitwise_and bitwise_or bitwise_xor copysign divide float_power floor_divide fmax fmin fmod greater "
        "greater_equal hypot isin kron less less_equal logaddexp logical_and logical_or logical_xor matmul maximum "
        "minimum multiply not_equal remainder subtract"
    ),
)
_FUNCTIONS = _OF_ONE_ARRAY | _OF_ARRAYS
# These give their arguments back, or views of them
_RETURN_ARGUMENTS = {"broadcast_arrays", "atleast_1d", "atleast_2d", "atleast_3d"}
# PyTorch wants arrays of the same type for these
_SAME_TYPE = {"cross", "matmul", "kron", "isclose", "allclose", "isin", "linalg.solve"}  # fmt: skip
# PyTorch reads values for these: for the size of the result, or since its solver runs on the CPU in part
_READ_VALUES = set(
    "argwhere flatnonzero nonzero unique linalg.cond linalg.eigh linalg.eigvals linalg.eigvalsh linalg.lstsq "
    "linalg.matrix_rank linalg.pinv linalg.svd linalg.svdvals".split()
)
# The options of functions of several arrays. All their other arguments are arrays.
_OPTIONS = {"axis", "axisa", "axisb", "axisc", "atol", "equal_nan", "period", "rcond", "rtol", "side"}  # fmt: skip


@functools.cache
def _function_at(path: str):
    return _put_item if path == "put_item" else operator.attrgetter(path)(np)


def call(path: str, *args, **kwargs):
    return _call(_function_at(path), args, kwargs)


_names: dict[object, str] = {}


def _name_of(function) -> str:
    """Return the name in the tables. Several of NumPy's names can mean the same function, such as `np.concat()`."""
    # A plain dict, not `functools.cache`: `torch.compile` reads a dict, but it cannot trace `str.lstrip()`
    name = _names.get(function)
    if name is None:
        is_linalg = "linalg" in getattr(function, "__module__", "")
        name = _names[function] = "linalg." * is_linalg + function.__name__.lstrip("_")
    return name


# Those of the tables now, which `torch.compile()` cannot add while it traces (on its first call in a new process). A
# name that this NumPy lacks, such as `unstack` before NumPy 2.1, stays out, as it would without this.
for _function in COMPOSITES:
    _name_of(_function)
for _path in _FUNCTIONS:
    try:
        _name_of(_function_at(_path))
    except AttributeError:
        pass


def _call(function, args, kwargs):
    name = _name_of(function)
    if not args:  # As in `np.sum(a=x)`
        args = (kwargs.pop(next(iter(inspect.signature(function).parameters))),)
    if name not in _FUNCTIONS:
        return _use_formula(function, name, args, kwargs)

    with torch._C.DisableTorchFunctionSubclass():
        like = _find([*args, *kwargs.values()])
        if name in _READ_VALUES and _is_captured(like):
            _refuse_in_graph(f"`np.{name}()`")

        def convert(x):
            if x is None or isinstance(x, str):
                return x
            new = _tensor(x, like)
            return new.clone() if name in _RETURN_ARGUMENTS and new is not x else new  # A `_constant()` is not for writing

        if name in _RETURN_ARGUMENTS:
            args = [convert(x) for x in args]
        elif name in JOINS:
            args = ([convert(x) for x in args[0]], *args[1:])
        elif name in _OF_ARRAYS:
            args = [convert(x) for x in args]
            kwargs = {k: v if k in _OPTIONS else convert(v) for k, v in kwargs.items()}
            if name in _SAME_TYPE:
                args = _promote(args)
        else:
            args = [convert(args[0]), *args[1:]]
        return _apply(_FUNCTIONS[name], args, kwargs)


def _use_formula(function, name: str, args, kwargs):
    if function not in COMPOSITES:
        raise NotImplementedError(
            f"`{name}()` of NumPy does not take tensors of PyTorch. Use a function of `torch`, or `np.get_value(x)` for the "
            "values of a tensor, without its derivatives."
        )
    like = _find([*args, *kwargs.values()])

    def convert(x):
        if function in LISTS:
            return tree(lambda i: adopt(i) if isinstance(i, torch.Tensor) else i, x)
        if _find(x) is not None:
            return adopt(_tensor(x, like))
        return np.asarray(x) if isinstance(x, list) else x

    def imitate(x):  # So that no values must leave a GPU
        is_float = isinstance(x, torch.Tensor) and x.is_floating_point()
        return np.broadcast_to(1.0, x.shape) if is_float else _value_of(x)

    function(*tree(imitate, args), **tree(imitate, kwargs))  # NumPy checks them
    kwargs = {k: convert(v) for k, v in kwargs.items()}
    return COMPOSITES[function](*map(convert, args), **kwargs)
