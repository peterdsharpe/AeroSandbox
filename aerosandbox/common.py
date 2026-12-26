"""Core base classes for AeroSandbox.

This module defines the fundamental abstract base classes that all AeroSandbox
objects inherit from, including `AeroSandboxObject`, `ExplicitAnalysis`, and
`ImplicitAnalysis`. It also provides utility functions for saving and loading
these objects.
"""

import aerosandbox.numpy as np
from aerosandbox.optimization.opti import Opti, OptiSol, get_opti
from abc import abstractmethod, ABC
import copy
import functools
import inspect
from typing import Any, Callable, Iterable
import dill
from pathlib import Path
import platform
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


def _float_results(results: dict[str, Any]) -> dict[str, Any]:
    """Convert the scalars in a dictionary of results, and in its lists, to `_FloatResult`."""

    def convert(x):
        if isinstance(x, (list, tuple)):
            return type(x)(convert(i) for i in x)
        if isinstance(x, (float, np.ndarray)) and np.ndim(x) == 0:
            return _FloatResult(x)
        return x

    return {k: convert(v) for k, v in results.items()}


def map_tensors(f: Callable, x):
    """Return a copy of a data structure where `f` was applied to the arrays of PyTorch and JAX."""
    if isinstance(x, AeroSandboxObject):
        result = copy.copy(x)
        result.__dict__ = map_tensors(f, x.__dict__)
        return result
    if isinstance(x, (list, tuple)):
        items = [map_tensors(f, i) for i in x]
        return type(x)(*items) if hasattr(x, "_fields") else type(x)(items)
    if isinstance(x, dict):
        return {k: map_tensors(f, v) for k, v in x.items()}
    return f(x) if np.library_of(x) in ("torch", "jax") else x


def get_numbers(x):
    """
    Return a copy of a data structure with numbers, in double precision, in place of the arrays of PyTorch and JAX.

    Solvers work with these. Then, only the last step, which gives derivatives to the solution, uses the arrays.
    """

    def get_number(x):
        value = np.get_value(x)
        return value.astype(float if value.dtype.kind == "f" else value.dtype)[()]

    return map_tensors(get_number, x)


def find_in(x, f: Callable):
    """Return the first result of `f` for something in a data structure that is not None, if any."""
    if isinstance(x, AeroSandboxObject):
        x = x.__dict__
    if isinstance(x, dict):
        x = x.values()
    elif not isinstance(x, (list, tuple)):
        return f(x)
    return next((found for i in x if (found := find_in(i, f)) is not None), None)


def are_known_to_be_equal(a, b) -> bool:
    """
    Return whether two objects are the same or have equal values, so that one can stand for both.

    Only plain numbers can be equal. Two unknowns, or two tensors with derivatives of their own, may differ.
    """
    if a is b:
        return True
    contents = [x.__dict__ if isinstance(x, AeroSandboxObject) else x for x in (a, b)]
    if not np.is_number(contents) or np.shape(a) != np.shape(b):
        return False
    return bool(np.all(a == b))


@functools.lru_cache
def _get_argument_names(cls: type) -> tuple[list[str], bool]:
    """Get the names of the arguments of a class, and whether it also takes others (`**kwargs`)."""
    # Decorators such as `ImplicitAnalysis.initialize` can add arguments, so look at the outside.
    signature = inspect.signature(cls.__init__, follow_wrapped=False)
    parameters = list(signature.parameters.values())[1:]  # Without `self`
    names = [
        p.name for p in parameters if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]
    return names, any(p.kind == p.VAR_KEYWORD for p in parameters)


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

    def __new__(cls, *args, **kwargs):
        """Create an object, but first check the names of the keyword arguments."""
        if kwargs:
            names, takes_others = _get_argument_names(cls)
            unexpected = [name for name in kwargs if name not in names]
            if unexpected and not takes_others:
                raise _unexpected_arguments_error(cls, unexpected)
        return super().__new__(cls)

    @abstractmethod
    def __init__(self):
        """Initialize the AeroSandboxObject (abstract method)."""
        pass

    def __setattr__(self, name: str, value: Any) -> None:
        """Set an attribute, but store arrays of PyTorch and CasADi as ones that work together with NumPy's."""
        super().__setattr__(name, np.adopt(value))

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
            if type(a) is type(b) and isinstance(a, dict):
                return a.keys() == b.keys() and all(are_equal(a[k], b[k]) for k in a)
            if type(a) is type(b) and isinstance(a, (list, tuple)):
                return len(a) == len(b) and all(are_equal(x, y) for x, y in zip(a, b))
            try:
                return bool(np.all(a == b))
            except (ValueError, TypeError):
                # For example, NumPy raises a ValueError when comparing arrays
                # with non-broadcastable shapes; such attributes are not equal.
                return False

        def get_attributes(obj) -> dict[str, Any]:
            # The metadata is about the file that an object was saved to, not about the object.
            return {k: v for k, v in obj.__dict__.items() if k != "_asb_metadata"}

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
            if np.is_symbolic(item):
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
        - If the arguments contain variables of an ``Opti``, that is the environment.
        - If ``opti`` is provided, the analysis is added to that environment
          but not solved (user must call ``opti.solve()`` later).

        A property ``opti_provided`` is also set to indicate which case applies.
        """

        @functools.wraps(init_method)
        def init_wrapped(self, *args, opti=None, **kwargs):
            if opti is None:
                opti = find_in([args, kwargs], get_opti)
            if opti is None:
                self.opti = Opti()
                self.opti_provided = False
            else:
                self.opti = opti
                self.opti_provided = True

            init_method(self, *args, **kwargs)

            if not self.opti_provided and self.opti.nx > 0:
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
