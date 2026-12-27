"""Core base classes for AeroSandbox.

This module defines the fundamental abstract base classes that all AeroSandbox
objects inherit from, including `AeroSandboxObject`, `ExplicitAnalysis`, and
`ImplicitAnalysis`. It also provides utility functions for saving and loading
these objects.
"""

import casadi as cas
import aerosandbox.numpy as np
from aerosandbox import _renamed, _version5
from aerosandbox.optimization.opti import Opti, OptiSol
from abc import abstractmethod, ABC
import copy
import functools
import inspect
from typing import Any, Callable, Iterable
import dill
from pathlib import Path
import platform
import sys
import warnings


class _FloatResult(np.float64):
    """
    A float that can still be indexed like an array of length 1, with a DeprecationWarning.

    Before AeroSandbox 4.3.0, many aerodynamic results were arrays of length 1 for scalar inputs.
    """

    __iter__ = None  # Otherwise, `__getitem__` would make this look like a sequence

    def __getitem__(self, index):
        warnings.warn(
            "This result is now a float, not an array of length 1, so it needs no index. "
            "In a future version of AeroSandbox, indexing it will be an error.",
            DeprecationWarning,
            stacklevel=2,
        )
        return np.array([float(self)])[index]


def _as_numpy(x: Any) -> Any:
    """
    Convert numbers of CasADi (a `cas.DM`), such as the output of a `cas.Function`, to a float or a NumPy array.

    Anything else stays as it is. With CasADi 3.8, NumPy's functions convert a `cas.DM` to an array with one column, which
    does not combine with 1D arrays. So no `AeroSandboxObject` stores one.
    """
    if not isinstance(x, cas.DM):
        return x
    return float(x) if x.is_scalar() else np.squeeze(x.full())


def _float_results(results: dict[str, Any]) -> "_Results":
    """Convert the scalars in a dictionary of results, and in its lists, to `_FloatResult`."""

    def convert(x):
        if isinstance(x, (list, tuple)):
            return type(x)(convert(i) for i in _version5.items(x))
        if isinstance(x, (float, np.ndarray)) and np.ndim(x) == 0:
            return _FloatResult(x)
        return x

    converted = {k: convert(v) for k, v in results.items()}
    if isinstance(results, _Results):  # Keep the old keys
        return _Results(
            converted, renamed=results._old_keys, old_values=results._old_values
        )
    return _Results(converted)


# The old keys of results that are angles in degrees, by default: one for each new name
_RENAMED_RESULT_KEYS = {
    old: new
    for old, new in _renamed.RENAMED.items()
    if old not in ("alfa", "twist_angle", "control_surface_mappings", "deflections")
}


def _is_batch(vector: Iterable) -> bool:
    """Whether the components of a vector are arrays, as for a batch of flight conditions (also of one, of shape (1,))."""
    return any(
        x.numel() > 1 if isinstance(x, (cas.MX, cas.SX, cas.DM)) else np.ndim(x) > 0
        for x in vector
    )


class _Vector:
    """
    A vector of results, such as `aero["F_g"]`: a list (or tuple) of its x, y, and z components, as before.

    In AeroSandbox 5.0, it is an array of shape (..., 3). So for a batch of flight conditions, `aero["F_g"][0]` is the
    vector of the first one, and iterating over it, as in `Fx, Fy, Fz = aero["F_g"]` or `np.array(aero["F_g"])`, gives
    one vector per flight condition. Here, these warn. `aero["F_g"][..., 0]` is the x-component in both versions, and
    `np.unstack(aero["F_g"], axis=-1)` gives the three components. (AeroSandbox iterates with `_version5.items()`.)
    """

    __slots__ = ()

    def __getitem__(self, index):
        if type(index) is tuple and len(index) == 2 and index[0] is Ellipsis:
            index = index[1]
        elif (
            # Not `[:]`, which is the same in AeroSandbox 5.0
            not (type(index) is slice and index == slice(None))
            and not _version5.is_inside(sys._getframe(1))
            and _is_batch(_version5.items(self))
        ):
            _version5.warn(
                'For a batch of flight conditions, an index of a vector of results, such as `aero["F_g"][0]`, gives '
                "components here, but the vectors of flight conditions in AeroSandbox 5.0, where the vector is an "
                "array of shape (..., 3). (So do functions of NumPy or pandas that read it by index.) Write "
                '`aero["F_g"][..., 0]` for a component, or `np.unstack(aero["F_g"], axis=-1)` for all three, which '
                "work in both versions."
            )
        return super().__getitem__(index)

    def __iter__(self):
        if _is_batch(_version5.items(self)):
            _version5.warn(
                "For a batch of flight conditions, iterating over a vector of results, as in "
                '`Fx, Fy, Fz = aero["F_g"]`, `*aero["F_w"]`, `np.array(aero["F_g"])`, `list()`, or `zip()`, gives its '
                "components here, but one vector per flight condition in AeroSandbox 5.0, where it is an array of "
                'shape (..., 3). Write `*np.unstack(aero["F_w"], axis=-1)` for the components, or '
                '`aero["F_g"][..., 0]` for one of them, which work in both versions.'
            )
        return super().__iter__()

    def __reduce__(self):  # For pickles and copies, which would iterate
        return type(self), (list(_version5.items(self)),)

    def _map_values(self, f: Callable) -> "_Vector":
        """Return the vector with `f` applied to each component, as for `OptiSol.value()`."""
        return type(self)(f(x) for x in _version5.items(self))


class _VectorList(_Vector, list):
    __slots__ = ()


class _VectorTuple(_Vector, tuple):
    __slots__ = ()


def _vector(x: Any) -> Any:
    """Return a vector of results that warns as `_Vector` does, if it is a list or tuple."""
    if type(x) is list:
        return _VectorList(x)
    if type(x) is tuple:
        return _VectorTuple(x)
    return x


_PARTS_IN_VERSION_5 = (
    "a tuple of read-only copies of the parts, placed in airplane axes"
)


def _warns_on_change(name: str, shown: str) -> Callable:
    """A method of `list` that changes it in place, which warns as `_PartsList` does."""
    method = getattr(list, name)

    @functools.wraps(method)
    def warning_method(self, *args, **kwargs):
        _version5.warn(
            f"{shown} changes `airplane.wings` (or `.fuselages`, `.propulsors`) here, but raises an error in AeroSandbox "
            f"5.0, where it is {_PARTS_IN_VERSION_5}. To add, remove, or replace parts, set it to a "
            f"new list, as in `airplane.wings = [*airplane.wings, new_wing]`, which works in both versions."
        )
        return method(self, *args, **kwargs)

    return warning_method


class _PartsList(list):
    """
    The wings, fuselages, or propulsors of an airplane, such as `airplane.wings`: a list, as before.

    In AeroSandbox 5.0, these are tuples of read-only copies of the parts, placed in airplane axes. So changing one in
    place raises an error there, as do `+` with a list and `.copy()`, and `==` with a list is False. Here, these warn.
    Setting a new list, as in `airplane.wings = [*airplane.wings, new_wing]`, works in both versions. Its slices and
    sums with another such list are such lists, as they are tuples in 5.0. Its copies and pickles are plain lists.
    """

    __slots__ = ()

    append = _warns_on_change("append", "`.append()`")
    extend = _warns_on_change("extend", "`.extend()`")
    insert = _warns_on_change("insert", "`.insert()`")
    pop = _warns_on_change("pop", "`.pop()`")
    remove = _warns_on_change("remove", "`.remove()`")
    clear = _warns_on_change("clear", "`.clear()`")
    sort = _warns_on_change("sort", "`.sort()`")
    reverse = _warns_on_change("reverse", "`.reverse()`")
    __setitem__ = _warns_on_change("__setitem__", "`[i] = ...`")
    __delitem__ = _warns_on_change("__delitem__", "`del [i]`")
    __iadd__ = _warns_on_change("__iadd__", "`+=`")
    __imul__ = _warns_on_change("__imul__", "`*=`")

    def __getitem__(self, index):
        item = list.__getitem__(self, index)
        return _PartsList(item) if type(index) is slice else item

    def _warn_plus(self) -> None:
        _version5.warn(
            "`+` of `airplane.wings` (or `.fuselages`, `.propulsors`) and a list gives a list here, but raises an error "
            f"in AeroSandbox 5.0, where it is {_PARTS_IN_VERSION_5}. Write "
            "`[*airplane.wings, new_wing]`, which works in both versions."
        )

    def __add__(self, other):
        if isinstance(other, _PartsList):  # Two tuples in AeroSandbox 5.0
            return _PartsList(list.__add__(self, other))
        if isinstance(other, list):
            self._warn_plus()
        return list.__add__(self, other)

    def __radd__(self, other):
        if not isinstance(other, list):
            return NotImplemented
        self._warn_plus()
        return list.__add__(other, self)

    def _warn_if_plain(self, other) -> None:
        if isinstance(other, list) and not isinstance(other, _PartsList):
            _version5.warn(
                "`==` (or `!=`) of `airplane.wings` (or `.fuselages`, `.propulsors`) and a list compares the parts "
                f"here, but is never equal in AeroSandbox 5.0, where it is {_PARTS_IN_VERSION_5}. "
                "Write `list(airplane.wings) == [...]`, which works in both versions."
            )

    def __eq__(self, other):
        self._warn_if_plain(other)
        return list.__eq__(self, other)

    def __ne__(self, other):
        self._warn_if_plain(other)
        return list.__ne__(self, other)

    __hash__ = None  # As for a list

    def copy(self) -> list:
        _version5.warn(
            "`airplane.wings.copy()` (or that of `.fuselages`, `.propulsors`) raises an error in AeroSandbox 5.0, where "
            f"it is {_PARTS_IN_VERSION_5}. Write `list(airplane.wings)`, which works in both versions."
        )
        return list(self)

    # Pickles and copies are plain lists, as before AeroSandbox 4.6
    def __reduce_ex__(self, protocol):
        return list, (list(self),)

    def _map_values(self, f: Callable) -> "_PartsList":
        """Return the list with `f` applied to each part, as for `OptiSol.value()`."""
        return _PartsList(f(x) for x in self)


# The keys of results that are vectors
_VECTORS = ("F_g", "F_b", "F_w", "M_g", "M_b", "M_w")


class _Results(dict):
    """
    The results of an analysis. A key of AeroSandbox 4.5 and earlier can still be read, with a warning that names the new
    one; as in AeroSandbox 5.0, it is not among the keys (so not in `keys()`, iteration, `in`, or a DataFrame).

    Parameters
    ----------
    results : dict
        The results, by their new keys.
    renamed : dict[str, str] | None
        The old keys, each with its new key. By default, the names of angles in degrees before AeroSandbox 4.6. Other keys
        of before 4.6, which analyses give here: 'wing_aero' (now 'wing_aero_components', a list with the results of each
        wing), 'CDi' ('CD_induced'), 'Xnp' ('x_np'), and the 'CDp' of `NonlinearLiftingLine` ('CD_profile'; in
        `run_with_stability_derivatives()`, 'CDp' is the derivative of 'CD' by the roll rate, as in the other analyses).
    old_values : dict[str, Any] | None
        The values of old keys that are not those of their new key, such as 'wing_aero'.
    """

    def __init__(
        self,
        results=(),
        /,
        renamed: dict[str, str] | None = None,
        old_values: dict[str, Any] | None = None,
    ):
        super().__init__(results)
        for key in _VECTORS:
            if key in self:
                super().__setitem__(key, _vector(super().__getitem__(key)))
        self._old_values = {} if old_values is None else dict(old_values)
        self._old_keys = {
            old: new
            for old, new in (
                _RENAMED_RESULT_KEYS if renamed is None else renamed
            ).items()
            if old not in self and (new in self or old in self._old_values)
        }

    def _warn(self, key) -> None:
        if key in self._old_keys and not super().__contains__(key):
            new = self._old_keys[key]
            _renamed.warn(
                _renamed.message("results", key, new, "key")
                if _renamed.RENAMED.get(key) == new
                else f"results: the key `{key}` is now `{new}`. AeroSandbox 5.0 raises an error for the old key."
            )

    def __getitem__(self, key):
        self._warn(key)
        return super().__getitem__(key)

    def __missing__(self, key):
        if key in self._old_values:
            return self._old_values[key]
        if key in self._old_keys:
            return super().__getitem__(self._old_keys[key])
        raise KeyError(key)

    def get(self, key, default=None):
        if key in self._old_keys and key not in self:
            self._warn(key)
            return self.__missing__(key)
        return super().get(key, default)

    def _map_values(self, f: Callable) -> "_Results":
        """Return results with `f` applied to each value, which keep the old keys, as for `OptiSol.value()`."""
        return _Results(
            {k: f(v) for k, v in self.items()},
            renamed=self._old_keys,
            old_values={k: f(v) for k, v in self._old_values.items()},
        )

    def copy(self) -> "_Results":
        """Return a shallow copy, which keeps the old keys."""
        return self._map_values(lambda v: v)


@functools.lru_cache
def _get_argument_names(cls: type) -> tuple[list[str], bool]:
    """Get the names of the arguments of a class, and whether it also takes others (`**kwargs`)."""
    # Decorators such as `ImplicitAnalysis.initialize` can add arguments, so look at the outside, inside the wrapper for
    # the names of before AeroSandbox 4.6.
    init = cls.__init__
    if getattr(init, "_takes_old_names", False):
        init = init.__wrapped__
    signature = inspect.signature(init, follow_wrapped=False)
    parameters = list(signature.parameters.values())[1:]  # Without `self`
    names = [
        p.name for p in parameters if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]
    return names, any(p.kind == p.VAR_KEYWORD for p in parameters)


@functools.cache
def _get_renamed(cls: type) -> dict[str, str]:
    """Return the old names of the angles in degrees of a class, among its arguments, methods, and properties."""
    names = set(inspect.signature(cls.__init__).parameters)
    return _renamed.renamed_in(names.union(*map(vars, cls.__mro__)))


def _unexpected_arguments_error(cls: type, unexpected: Iterable[str]) -> TypeError:
    """Make an error for unexpected keyword arguments, which names those that `cls` takes."""
    names, _ = _get_argument_names(cls)
    return TypeError(
        f"{cls.__name__}() got unexpected keyword argument(s): "
        f"{', '.join(repr(name) for name in unexpected)}. Its arguments are: {', '.join(names)}."
    )


def _warn_about_unexpected_arguments(cls: type, unexpected: Iterable[str]) -> None:
    """Warn in the constructor of a class that ignored unexpected arguments before AeroSandbox 4.3.0."""
    warnings.warn(
        f"{_unexpected_arguments_error(cls, unexpected)} The unexpected ones have no effect, and will be "
        f"an error in a future version of AeroSandbox.",
        FutureWarning,
        stacklevel=3,
    )


# Attributes that are not data of an object: not saved to files, and not compared by `==`. The metadata is about the file
# that an object was saved to. The reference values of an airplane from its geometry tell if it changed later.
_NOT_DATA = ("_asb_metadata", "_references_from_geometry", "_geometry_of_references")


class AeroSandboxObject(ABC):
    """Abstract base class for all AeroSandbox objects.

    This class provides common functionality for AeroSandbox objects, including:

    - Value-based equality comparison (via ``__eq__``)
    - Serialization to/from disk (via ``save`` method and ``load`` function)
    - Shallow and deep copying (via ``copy`` and ``deepcopy`` methods)

    All geometry objects (Airplane, Wing, Airfoil, etc.) and analysis objects
    inherit from this class.

    Notes
    -----
    This is an abstract class and cannot be instantiated directly. Subclasses
    must implement the ``__init__`` method.
    """

    _asb_metadata: dict[str, str] | None = None

    def __init_subclass__(cls, **kwargs):
        """
        Let the constructors of AeroSandbox take the names of angles of before 4.6, and the methods of other classes that
        override those of AeroSandbox by such names work, with a warning. (See `aerosandbox._renamed`.)
        """
        super().__init_subclass__(**kwargs)
        if cls.__module__.split(".")[0] == "aerosandbox":
            init = vars(cls).get("__init__")
            if inspect.isfunction(init) and _renamed.get_rules(init)[2]:
                cls.__init__ = _renamed.renamed_arguments(init)
                cls.__init__._takes_old_names = True  # For `_get_argument_names()`
            for old, new in _renamed.RENAMED.items():  # Also for `super().mean_sweep_angle()` in an override
                method = vars(cls).get(new)
                if inspect.isfunction(method) and (
                    getattr(getattr(cls, old, None), "_is_old_name", True)
                ):
                    setattr(cls, old, _renamed.old_method(old, method))
            return
        for name, method in list(vars(cls).items()):
            if not inspect.isfunction(method):
                continue
            new = _renamed.RENAMED.get(name)
            if (
                new is not None
                and new not in vars(cls)
                and any(new in vars(b) for b in cls.__mro__[1:])
            ):  # Else, AeroSandbox would not call it
                _renamed.warn(_renamed.message(cls.__name__, name, new, "method"))
                setattr(cls, new, method)
                continue
            base = next(
                (vars(b)[name] for b in cls.__mro__[1:] if name in vars(b)), None
            )
            old_names = _renamed.old_names_of_override(method, base)
            if old_names:  # Else, the method would get the new names in its `**kwargs`
                _renamed.warn(
                    " ".join(
                        _renamed.message(f"{cls.__name__}.{name}()", old, new)
                        for old, new in old_names.items()
                    )
                )
                setattr(cls, name, _renamed.with_old_names(method, old_names))

    def __new__(cls, *args, **kwargs):
        """Create an object, but first check the names of the keyword arguments."""
        if kwargs:
            names, takes_others = _get_argument_names(cls)
            renamed = _get_renamed(cls)
            unexpected = [
                name for name in kwargs if name not in names and name not in renamed
            ]
            if unexpected and not takes_others:
                raise _unexpected_arguments_error(cls, unexpected)
        return super().__new__(cls)

    @abstractmethod
    def __init__(self):
        """Initialize the AeroSandboxObject (abstract method)."""
        pass

    def __setattr__(self, name: str, value: Any) -> None:
        """Set an attribute, but store numbers of CasADi as NumPy arrays or floats."""
        if name in _renamed.RENAMED and self._is_renamed(name):
            # Else, `xsec.twist = 3` would add an attribute that nothing reads
            name = self._warn_renamed(name)
        super().__setattr__(name, _as_numpy(value))

    def __getattr__(self, name: str) -> Any:
        """Get an angle in degrees by its name of before AeroSandbox 4.6; Python calls this only for names it didn't find."""
        if name in _renamed.RENAMED and self._is_renamed(name):
            return getattr(self, self._warn_renamed(name))
        if name.startswith("__") and name.endswith("__"):  # Such as `__deepcopy__`, which Python looks for often
            raise AttributeError(name, name=name, obj=self)
        attribute = getattr(type(self), name, None)  # A property gives itself here
        if hasattr(type(attribute), "__get__"):
            # A property that raised an `AttributeError` inside: show its own error
            return attribute.__get__(self, type(self))
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}",
            name=name,
            obj=self,
        )

    def _is_renamed(self, name: str) -> bool:
        """Return whether this is the old name of an angle in degrees of this object."""
        return name in _get_renamed(type(self)) or (
            _renamed.RENAMED[name] in vars(self) and name not in vars(self)
        )

    def _warn_renamed(self, name: str) -> str:
        """Warn about the old name of an angle in degrees, and return the new one."""
        new = _renamed.RENAMED[name]
        _renamed.warn(_renamed.message(type(self).__name__, name, new, "attribute"))
        return new

    def __setstate__(self, state: dict | tuple) -> None:
        """Restore an object from a pickle or a copy, also one of before AeroSandbox 4.6, with other names of angles."""
        renamed = _get_renamed(type(self))
        state, slots = state if isinstance(state, tuple) else (state, None)  # With `__slots__`
        self.__dict__.update({renamed.get(k, k): v for k, v in (state or {}).items()})
        for k, v in (slots or {}).items():
            object.__setattr__(self, renamed.get(k, k), v)

    def __eq__(self, other):
        """Check if two AeroSandbox objects are value-equivalent.

        This provides a more sensible default for classes that represent
        physical objects than checking for memory equivalence. Comparison is
        done by checking if the two objects are of the same type and have
        identical ``__dict__`` contents.

        Parameters
        ----------
        other : object
            Another object to compare against.

        Returns
        -------
        bool
            True if the objects are equal (same type and identical attribute
            values), False otherwise.
        """
        if self is other:  # If they point to the same object in memory, they're equal
            return True

        if type(self) is not type(
            other
        ):  # If they are of different types, they cannot be equal
            return False

        def are_equal(a, b) -> bool:
            # Containers are compared item by item, since they may contain arrays.
            if isinstance(a, dict) and isinstance(
                b, dict
            ):  # Also results, and these loaded from a file
                return a.keys() == b.keys() and all(are_equal(a[k], b[k]) for k in a)
            # As from a file
            plain = {_VectorList: list, _VectorTuple: tuple, _PartsList: list}
            if plain.get(type(a), type(a)) is plain.get(type(b), type(b)) and (
                isinstance(a, (list, tuple))
            ):
                return len(a) == len(b) and all(
                    are_equal(x, y)
                    for x, y in zip(_version5.items(a), _version5.items(b))
                )
            try:
                return bool(np.all(a == b))
            except (ValueError, TypeError):
                # For example, NumPy raises a ValueError when comparing arrays
                # with non-broadcastable shapes; such attributes are not equal.
                return False

        def get_attributes(obj) -> dict[str, Any]:
            return {k: v for k, v in obj.__dict__.items() if k not in _NOT_DATA}

        return are_equal(get_attributes(self), get_attributes(other))

    def save(
        self,
        filename: str | Path | None = None,
        verbose: bool = True,
        automatically_add_extension: bool = True,
        allow_pickle: bool = False,
    ) -> None:
        """Save the object to a ``.asb`` file, which ``aerosandbox.load()`` can read.

        The file is text (JSON) with the names and values of all attributes, so
        you can read it, compare two versions, and share it. Loading it gives an
        equal object (except for the ``opti`` of an analysis, which is not saved),
        also in another Python version or on another computer, and never runs code
        from the file.

        The file can store numbers, strings, booleans, None, NumPy arrays, lists,
        tuples, dictionaries, AeroSandbox objects, the ``analysis`` of a ``Trim``, and
        the spacing functions in ``aerosandbox.numpy`` (such as ``np.cosspace``) in
        attributes and options for these. It cannot store complex numbers, sets,
        other functions, objects of your own classes, or the analyses that run
        another program (``AVL``, ``MSES``, and ``XFoil``). See ``allow_pickle`` for
        these.

        Parameters
        ----------
        filename : str | Path | None, optional
            The filename to save this object to. Should be a ``.asb`` file.
            If None, uses the object's ``name`` attribute if available,
            otherwise defaults to "untitled".
        verbose : bool, optional
            If True, print a message to the console on successful save.
            Default is True.
        automatically_add_extension : bool, optional
            If True, automatically add the ``.asb`` extension to the filename
            if it has none. A ``filename`` with a dot, such as "wing v1.2", counts
            as having one, and stays as it is. Default is True.
        allow_pickle : bool, optional
            What to do if the object contains something that is not data, such as
            a function. If False (the default), raise an error. If True, save the
            object with the ``dill`` library instead. Loading such a file can run
            any code that its author put into it, so ``aerosandbox.load()`` also
            needs ``allow_pickle=True`` to read it. It may not load in another
            version of Python or AeroSandbox.

        Returns
        -------
        None
            Writes the object to disk.

        Raises
        ------
        TypeError
            If the object contains something that is not data, and ``allow_pickle``
            is False. The message names the attribute.
        ValueError
            If the object contains CasADi expressions, such as optimization
            variables, and ``allow_pickle`` is False. Save the solved object
            instead: ``sol(airplane).save()``. (With ``allow_pickle=True``, CasADi
            can save them within ``with casadi.global_pickle_context():``, and load
            them within ``with casadi.global_unpickle_context():``.)

        Examples
        --------
        >>> wing = asb.Wing(name="Main Wing", symmetric=True)
        >>> wing.save("wing.asb")
        >>> asb.load("wing.asb", verbose=False) == wing
        True
        """
        if filename is None:
            try:
                filename = self.name
            except AttributeError:
                filename = "untitled"
            if automatically_add_extension and Path(filename).suffix != ".asb":
                filename = f"{filename}.asb"  # Also if the name contains a dot

        filename = Path(filename)

        if filename.suffix == "" and automatically_add_extension:
            filename = filename.with_suffix(".asb")

        import aerosandbox as asb
        from aerosandbox import _data_format

        metadata = {
            "asb_version": asb.__version__,
            "python_version": platform.python_version(),
        }
        try:
            contents = _data_format.dumps(self, metadata).encode()
        except (TypeError, ValueError) as e:
            if not allow_pickle:
                if isinstance(e, ValueError):
                    raise
                raise TypeError(
                    f"Cannot save this object as data, because {e}.\n"
                    f"To save it anyway, use `save(allow_pickle=True)`. Only `asb.load(allow_pickle=True)` can load "
                    f"such a file. That can run code, so others should only do it if they trust you."
                ) from e
            self._asb_metadata = metadata
            contents = dill.dumps(self)

        if verbose:
            print(f"Saving {str(self)} to:\n\t{filename}...")

        filename.write_bytes(contents)

    def copy(self):
        """Return a shallow copy of the object."""
        return copy.copy(self)

    def deepcopy(self):
        """Return a deep copy of the object."""
        return copy.deepcopy(self)

    def substitute_solution(
        self,
        sol: OptiSol,
        inplace: bool | None = None,
    ):
        """Substitute a solution from CasADi's solver recursively.

        .. deprecated::
            This function is deprecated and will be removed in a future version.
            Use ``sol(x)``, which now works recursively on complex data structures.

        Parameters
        ----------
        sol : OptiSol
            The solution object from a solved optimization problem.
        inplace : bool | None, optional
            If True, modify this object in-place. If False, return a modified
            copy. Default is True.

        Returns
        -------
        None or AeroSandboxObject
            If ``inplace=True``, returns None (modifies self in-place).
            If ``inplace=False``, returns a new object with substituted values.
        """
        import warnings

        warnings.warn(
            "This function is deprecated and will break at some future point.\n"
            "Use `sol(x)`, which now works recursively on complex data structures.",
            DeprecationWarning,
            stacklevel=2,
        )

        # Set defaults
        if inplace is None:
            inplace = True

        def convert(item):
            """Convert CasADi symbolic types to numeric values recursively."""
            # If it can be converted, do the conversion.
            if np._is_symbolic(item, recursive=False):
                return sol(item)

            t = type(item)

            # If it's a Python iterable, recursively convert it, and preserve the type as best as possible.
            if issubclass(t, list):
                return [convert(i) for i in item]
            if issubclass(t, tuple):
                return tuple([convert(i) for i in item])
            if issubclass(t, set) or issubclass(t, frozenset):
                return {convert(i) for i in item}
            if issubclass(t, dict):
                return {convert(k): convert(v) for k, v in item.items()}

            # Skip certain Python types
            for type_to_skip in (
                bool,
                str,
                int,
                float,
                complex,
                range,
                type(None),
                bytes,
                bytearray,
                memoryview,
            ):
                if issubclass(t, type_to_skip):
                    return item

            # Skip Opti and OptiSol types
            for type_to_skip in (Opti, OptiSol):
                if issubclass(t, type_to_skip):
                    return item

            # If it's any other type, try converting its attribute dictionary:
            try:
                newdict = {k: convert(v) for k, v in item.__dict__.items()}

                if inplace:
                    for k, v in newdict.items():
                        setattr(item, k, v)

                    return item

                else:
                    newitem = copy.copy(item)
                    for k, v in newdict.items():
                        setattr(newitem, k, v)

                    return newitem

            except AttributeError:
                pass

            # Try converting it blindly. This will catch most NumPy-array-like types.
            try:
                return sol(item)
            except (NotImplementedError, TypeError, ValueError):
                pass

            # At this point, we're not really sure what type the object is. Raise a warning and return the item, then hope for the best.
            import warnings

            warnings.warn(
                f"In solution substitution, could not convert an object of type {t}.\n"
                f"Returning it and hoping for the best.",
                UserWarning,
            )

            return item

        result = convert(self)
        convert = None  # It refers to itself, which would keep the solution in memory
        if not inplace:
            return result


def load(
    filename: str | Path,
    verbose: bool = True,
    allow_pickle: bool = False,
) -> AeroSandboxObject:
    """Load an AeroSandbox object from a ``.asb`` file.

    By default, this is safe for files that you do not trust: it only reads
    data, creates only AeroSandbox objects, and never runs code from the file.
    But a hostile file can still have any values, also of a wrong type or size: it
    can make loading it take all of your time or memory, and what you do with the
    object afterwards can fail, give wrong results, or use a file path that it names
    (as ``save()`` without a filename does with ``name``).

    Files from AeroSandbox 4.2 and earlier, and files saved with
    ``save(allow_pickle=True)``, are different: loading one can run any code that
    its author put into it. So these raise an error, unless you set
    ``allow_pickle=True``.

    Parameters
    ----------
    filename : str | Path
        The filename to load from. Should be a ``.asb`` file.
    verbose : bool, optional
        If True, print a message to the console on successful load.
        Default is True.
    allow_pickle : bool, optional
        If True, also load files that can run code (see above). Only use this for
        files that you made yourself, or got from someone you trust.
        Default is False.

    Returns
    -------
    AeroSandboxObject
        The object from the file.

    Raises
    ------
    ValueError
        If the file is damaged, needs a newer version of AeroSandbox, or can run
        code while ``allow_pickle`` is False.

    Warnings
    --------
    UserWarning
        If the AeroSandbox version used to save the file (or, for files that can
        run code, the Python version) differs from the current version, a warning
        is raised about potential compatibility issues.

    Examples
    --------
    Save an airplane, and load it again:

    >>> airplane.save("airplane.asb")
    >>> airplane = asb.load("airplane.asb")

    Convert all your files from AeroSandbox 4.2 and earlier in a folder:

    >>> from pathlib import Path
    >>> for file in Path("my_designs").glob("*.asb"):
    ...     asb.load(file, allow_pickle=True).save(file)
    """
    import aerosandbox as asb
    from aerosandbox import _data_format

    filename = Path(filename)
    contents = filename.read_bytes()

    is_data = contents.lstrip().startswith(b"{")  # No pickle starts like this.

    if is_data:
        try:
            obj, metadata = _data_format.loads(contents)
        except (
            ArithmeticError,
            AttributeError,
            LookupError,
            RecursionError,
            TypeError,
            ValueError,
        ) as e:
            reason = e if isinstance(e, ValueError) else f"it is damaged ({e!r})"
            raise ValueError(f"Cannot load '{filename}': {reason}.") from e
        obj._asb_metadata = metadata
    elif allow_pickle:
        obj = dill.loads(contents)
    else:
        raise ValueError(
            f"'{filename}' was saved with AeroSandbox 4.2 or earlier, or with `save(allow_pickle=True)`, or it is "
            f"not an AeroSandbox file.\n"
            f"Loading such a file can run any code that its author put into it. If you made it yourself, or trust "
            f"the person who did, use `asb.load(filename, allow_pickle=True)`.\n"
            f"To convert it to the safe format, `save()` the loaded object again."
        )

    # At this point, the object is loaded
    metadata = getattr(obj, "_asb_metadata", None)
    if metadata is None:
        warnings.warn(
            "This object was saved without metadata. This may cause compatibility issues.",
            stacklevel=2,
        )
        return obj

    # Check if the Python version is different
    if not is_data:
        try:
            saved_python_version = metadata["python_version"]
            current_python_version = platform.python_version()

            if (
                saved_python_version.split(".")[:2]
                != current_python_version.split(".")[:2]
            ):
                warnings.warn(
                    f"This object was saved with Python {saved_python_version}, but you are currently using Python {current_python_version}.\n"
                    f"This may cause compatibility issues.",
                    stacklevel=2,
                )

        except KeyError:
            warnings.warn(
                "This object was saved without Python version info metadata. This may cause compatibility issues.",
                stacklevel=2,
            )

    # Check if the AeroSandbox version is different
    try:
        saved_asb_version = metadata["asb_version"]

        if saved_asb_version != asb.__version__:
            warnings.warn(
                f"This object was saved with AeroSandbox {saved_asb_version}, but you are currently using AeroSandbox {asb.__version__}.\n"
                f"This may cause compatibility issues.",
                stacklevel=2,
            )

    except KeyError:
        warnings.warn(
            "This object was saved without AeroSandbox version info metadata. This may cause compatibility issues.",
            stacklevel=2,
        )

    if verbose:
        # Not `str(obj)`, which would run code on values that may be hostile
        print(f"Loaded {type(obj).__qualname__} from:\n\t{filename}")

    return obj


class ExplicitAnalysis(AeroSandboxObject):
    """Base class for explicitly-solved analyses.

    An explicit analysis is one that can be computed directly from its inputs
    without requiring iteration or solving a system of equations. Examples
    include simple aerodynamic panel methods or lookup-table-based models.

    This class provides the "analysis-specific options" feature, which allows
    geometry objects to be tagged with flags that change how different analyses
    act on them.

    Attributes
    ----------
    default_analysis_specific_options : dict[type, dict[str, Any]]
        Default values for analysis-specific options, keyed by geometry type.
        Subclasses should override this to specify their default options.

    Examples
    --------
    An example of what ``default_analysis_specific_options`` might look like
    for a vortex-lattice method aerodynamic analysis:

    >>> default_analysis_specific_options = {
    ...     asb.Airplane: dict(
    ...         profile_drag_coefficient=0
    ...     ),
    ...     asb.Wing: dict(
    ...         spanwise_resolution=12,
    ...         spanwise_spacing="cosine",
    ...         chordwise_resolution=12,
    ...         chordwise_spacing="cosine",
    ...     )
    ... }
    """

    default_analysis_specific_options: dict[type, dict[str, Any]] = {}

    def get_options(
        self,
        geometry_object: AeroSandboxObject,
    ) -> dict[str, Any]:
        """Retrieve analysis-specific options for a geometry object.

        Combine this analysis's default options for the given geometry type
        with any options declared on the geometry object itself. Geometry
        options override the analysis defaults.

        Parameters
        ----------
        geometry_object : AeroSandboxObject
            An instance of an AeroSandbox geometry object, such as an Airplane,
            Wing, etc. For this function to be useful, the geometry object
            should have ``analysis_specific_options`` defined. See the
            ``asb.Airplane`` constructor for an example.

        Returns
        -------
        dict[str, Any]
            A dictionary combining this analysis's default options with the
            geometry's declared options. Keys are option names (strings),
            and values are the option values.

        Warnings
        --------
        UserWarning
            If the geometry object declares an analysis-specific option that
            is not in this analysis's defaults, a warning is raised (this
            potentially indicates a typo).
        """
        ### Determine the types of both this analysis and the geometry object.
        analysis_type: type = self.__class__
        geometry_type: type = geometry_object.__class__

        ### Determine whether this analysis and the geometry object have options that specifically reference each other or not.
        try:
            analysis_options_for_this_geometry = self.default_analysis_specific_options[
                geometry_type
            ]
            assert hasattr(analysis_options_for_this_geometry, "items")
        except (AttributeError, KeyError, AssertionError):
            analysis_options_for_this_geometry = None

        try:
            geometry_options_for_this_analysis = (
                geometry_object.analysis_specific_options[analysis_type]
            )
            assert hasattr(geometry_options_for_this_analysis, "items")
        except (AttributeError, KeyError, AssertionError):
            geometry_options_for_this_analysis = None

        ### Now, merge those options (with logic depending on whether they exist or not)
        if analysis_options_for_this_geometry is not None:
            options = copy.deepcopy(analysis_options_for_this_geometry)
            if geometry_options_for_this_analysis is not None:
                for k, v in geometry_options_for_this_analysis.items():
                    if k in analysis_options_for_this_geometry.keys():
                        options[k] = v
                    else:
                        import warnings

                        allowable_keys = [
                            f'"{k}"' for k in analysis_options_for_this_geometry.keys()
                        ]
                        warnings.warn(
                            f"\nAn object of type '{geometry_type.__name__}' declared the analysis-specific option '{k}' for use with analysis '{analysis_type.__name__}'.\n"
                            f"This was unexpected! Allowable analysis-specific options for '{geometry_type.__name__}' with '{analysis_type.__name__}' are:\n"
                            "\t" + "\n\t".join(allowable_keys) + "\n"
                            "Did you make a typo?",
                            stacklevel=2,
                        )

        else:
            if geometry_options_for_this_analysis is not None:
                options = copy.deepcopy(geometry_options_for_this_analysis)
            else:
                options = {}

        return options


class ImplicitAnalysis(AeroSandboxObject):
    """Base class for implicitly-solved analyses.

    An implicit analysis requires solving a system of equations (e.g., via
    iteration or numerical optimization) to determine the solution. Examples
    include nonlinear aerodynamic solvers or coupled aerostructural analyses.

    This class provides infrastructure for working with AeroSandbox's ``Opti``
    optimization environment. Subclasses should use the ``@ImplicitAnalysis.initialize``
    decorator on their ``__init__`` methods.

    Notes
    -----
    The key difference from ``ExplicitAnalysis`` is that implicit analyses
    require an optimization environment (``asb.Opti``) to solve. If the user
    doesn't provide one, a new one is created and the problem is solved
    automatically. If the user provides an existing ``Opti`` environment, the
    analysis is added to it but not solved (allowing multi-disciplinary coupling).
    """

    @staticmethod
    def initialize(init_method):
        """Decorate the ``__init__`` method of ImplicitAnalysis subclasses.

        This decorator ensures that every ImplicitAnalysis has an ``opti``
        property pointing to an optimization environment (``asb.Opti``).

        Parameters
        ----------
        init_method : callable
            The ``__init__`` method to be decorated.

        Returns
        -------
        callable
            The wrapped ``__init__`` method with ``opti`` parameter handling.

        Examples
        --------
        >>> class MyAnalysis(ImplicitAnalysis):
        ...
        ...     @ImplicitAnalysis.initialize
        ...     def __init__(self):
        ...         self.a = self.opti.variable(init_guess=1)
        ...         self.b = self.opti.variable(init_guess=2)
        ...         self.opti.subject_to(self.a == self.b ** 2)

        Notes
        -----
        The decorator adds an optional ``opti`` parameter to the ``__init__``
        method:

        - If ``opti`` is not provided, a new ``asb.Opti`` environment is
          created, the analysis is solved, and results are substituted in-place.
        - If ``opti`` is provided, the analysis is added to that environment
          but not solved (user must call ``opti.solve()`` later).

        A property ``opti_provided`` is also set to indicate which case applies.
        """

        @functools.wraps(init_method)
        def init_wrapped(self, *args, opti=None, **kwargs):
            if opti is None:
                self.opti = Opti()
                self.opti_provided = False
            else:
                self.opti = opti
                self.opti_provided = True

            init_method(self, *args, **kwargs)

            if not self.opti_provided and not self.opti.x.shape == (0, 1):
                sol = self.opti.solve(verbose=False)
                self.__dict__ = sol(self.__dict__)

        return init_wrapped

    def save(self, *args, **kwargs) -> None:
        """Save the analysis to a file, without its optimization environment.

        See `AeroSandboxObject.save()` for the arguments. The environment and its
        solution are CasADi objects, which cannot be saved. All results of a solved
        analysis are kept.
        """
        analysis = self.copy()
        for key, value in self.__dict__.items():
            if isinstance(value, (Opti, OptiSol)):
                setattr(analysis, key, None)
        super(ImplicitAnalysis, analysis).save(*args, **kwargs)

    class ImplicitAnalysisInitError(Exception):
        """Exception raised when an ImplicitAnalysis is not properly initialized.

        This error occurs when an ImplicitAnalysis subclass's ``__init__`` method
        was not decorated with ``@ImplicitAnalysis.initialize``.
        """

        def __init__(
            self,
            message="""
    Your ImplicitAnalysis object doesn't have an `opti` property!
    This is almost certainly because you didn't decorate your object's __init__ method with 
    `@ImplicitAnalysis.initialize`, which you should go do.
                     """,
        ):
            self.message = message
            super().__init__(self.message)

    @property
    def opti(self):
        """Return the optimization environment for this analysis.

        Returns
        -------
        Opti
            The ``asb.Opti`` optimization environment.

        Raises
        ------
        ImplicitAnalysisInitError
            If the ``__init__`` method was not decorated with
            ``@ImplicitAnalysis.initialize``.
        """
        try:
            if (
                self._opti is None
            ):  # If this analysis was loaded from a file; see `save()`
                self._opti = Opti()
            return self._opti
        except AttributeError:
            raise self.ImplicitAnalysisInitError()

    @opti.setter
    def opti(self, value: Opti):
        self._opti = value

    @property
    def opti_provided(self):
        """Return whether an ``Opti`` environment was provided by the user.

        Returns
        -------
        bool
            True if the user provided an ``Opti`` environment, False if one
            was created automatically.

        Raises
        ------
        ImplicitAnalysisInitError
            If the ``__init__`` method was not decorated with
            ``@ImplicitAnalysis.initialize``.
        """
        try:
            return self._opti_provided
        except AttributeError:
            raise self.ImplicitAnalysisInitError()

    @opti_provided.setter
    def opti_provided(self, value: bool):
        self._opti_provided = value
