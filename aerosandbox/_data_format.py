"""The data-only format of `.asb` files, for `AeroSandboxObject.save()` and `aerosandbox.load()`.

A file is JSON text (with Python's `NaN` and `Infinity`). Numbers, strings, lists, and dictionaries
with strings as keys are stored as they are. Everything else is a JSON object whose first key
starts with `$`:

* `{"$object": "Wing", "name": ...}`: an AeroSandbox object, with its attributes. A class within
  another class has a name such as `AeroBuildup.AeroComponentResults`. If the object is used in
  several places, it also has a number, `"$id": 1`, and the other places have `{"$ref": 1}`.
* `{"$array": [[...]], "dtype": "float64", "shape": [2, 3]}`: a NumPy array.
* `{"$scalar": 1.5, "dtype": "float64"}`: a NumPy scalar.
* `{"$tuple": [...]}`: a tuple.
* `{"$dict": [[key, value], ...]}`: a dictionary with other keys. A key can be a class, such as
  `{"$class": "AVL"}` (as in `analysis_specific_options`).

Two kinds of entries are not data, so each is only valid in one place:

* `{"$function": "cosspace"}`: a spacing function from `aerosandbox.numpy`. Only as an attribute or
  option whose name ends with `_spacing_function`.
* `{"$class": "LiftingLine"}`, or with options (from `functools.partial()`),
  `{"$partial": {"$class": "LiftingLine"}, "args": [...], "keywords": {...}}`: an analysis. Only as
  the attribute `analysis` of a `Trim`.

Files can be hostile, so `loads()` keeps to these rules, and so must every change of it:

* It calls nothing that the file provides, and no method of an object that it has created: not even
  indirectly, by iterating, unpacking, comparing, hashing, or printing one.
* It checks that the parts of an entry have exactly the plain type that it expects, before use.
* An attribute cannot replace a method or a property of its object, or have a name like `__x__` or
  `_x_`. (Python and libraries look for such names. NumPy reads any memory address that
  `__array_interface__` gives.)
* It imports nothing that the file names.

`dumps()` keeps to the same rules, so that every file can be loaded.
"""

import functools
import importlib
import inspect
import json
from typing import Any

import numpy as np

from aerosandbox.numpy import (
    cosspace,
    geomspace,
    is_symbolic,
    linspace,
    logspace,
    sinspace,
)

# The newest version of the format that this version reads. 1: AeroSandbox 4.3 to 4.6. 2: 5.0, whose airplanes are
# trees of parts, which 4.x would load without wings; files of 1 still load. A later 5.x need not increase it for a new
# class or a new attribute with an underscore, which older versions refuse by name (see `loads()`). For a new public
# attribute, which older versions would keep without reading it, it writes a higher version only in the files that hold
# that attribute with another value than its default, so that older versions refuse just these, and read all others.
# A file of a 5.x release loads in each later 5.x, as the FAQ promises: so a later release keeps reading this version, and
# reads an attribute that it renamed, also one with an underscore, by its old name too (see `aerosandbox._renamed`).
FORMAT_VERSION = 2

_DTYPES = [
    "bool",
    "str",
    "float16",
    "float32",
    "float64",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
]

_FUNCTIONS = {
    f.__name__: f for f in (linspace, cosspace, sinspace, logspace, geomspace)
}

# The modules with classes of AeroSandbox objects that `import aerosandbox` does not import
_OTHER_MODULES = [
    "aerosandbox.atmosphere.thermodynamics.gas",
    "aerosandbox.library.gust_pitch_control",
    "aerosandbox.library.power_battery",
    "aerosandbox.structures.tube_spar_bending",
    "aerosandbox.manufacturing.materials",
    "aerosandbox.manufacturing.wing_structure",
]

# These analyses run a program, and the command is one of their attributes. A file with such an
# object could name any program.
_CLASSES_THAT_RUN_PROGRAMS = ("AVL", "MSES", "XFoil")


def _get_classes() -> dict[str, type]:
    """
    Return all classes of AeroSandbox objects that are part of AeroSandbox, by qualified name: those of its modules,
    not of its tests (a module in a `test_...` package, or a class made inside a function), which come and go with the
    tests a process happens to run.
    """
    from aerosandbox.common import AeroSandboxObject

    for module in _OTHER_MODULES:
        importlib.import_module(module)

    classes = {}

    def add(cls):
        parts = cls.__module__.split(".")
        if (
            parts[0] == "aerosandbox"
            and not any(part.startswith("test_") or part == "conftest" for part in parts)
            and "<locals>" not in cls.__qualname__
        ):
            classes[cls.__qualname__] = cls
        for subclass in cls.__subclasses__():
            add(subclass)

    add(AeroSandboxObject)
    return classes


def _is_safe_analysis(cls: type) -> bool:
    """Return whether this is a class of analyses that run no other program, such as `AeroBuildup`."""
    from aerosandbox.common import ExplicitAnalysis, ImplicitAnalysis

    return (
        issubclass(cls, (ExplicitAnalysis, ImplicitAnalysis))
        and cls.__qualname__ not in _CLASSES_THAT_RUN_PROGRAMS
    )


def _is_attribute_name(name: str, cls: type) -> bool:
    """Return whether the objects of a class can have an attribute with this name in a file."""
    if name.startswith(("$", "__")) or (name.startswith("_") and name.endswith("_")):
        return False
    from aerosandbox.common import _Default

    for c in cls.__mro__:
        # Only data, such as a default value, or an input with a default, can be replaced
        if name in vars(c):
            value = vars(c)[name]
            return type(value) is _Default or not (
                callable(value) or hasattr(type(value), "__get__")
            )
    return True


def _is_place_for_analysis(name: str, cls: type) -> bool:
    """Return whether this attribute of a class holds a class of analyses."""
    return cls.__qualname__ == "Trim" and name == "analysis"


def _is_place_for_function(name) -> bool:
    """Return whether an attribute or option with this name holds a spacing function."""
    return type(name) is str and name.endswith("_spacing_function")


def dumps(obj, metadata: dict[str, str]) -> str:
    """
    Convert an AeroSandbox object to the text of a `.asb` file.

    Parameters
    ----------
    obj : AeroSandboxObject
        The object to store.
    metadata : dict[str, str]
        The versions of the software that writes the file, for the top of the file.

    Returns
    -------
    str
        The text.

    Raises
    ------
    TypeError
        If the object contains something that is not data. The message names the attribute.
    ValueError
        If the object contains CasADi expressions, which have no value yet.
    """
    from aerosandbox.common import (
        AeroSandboxObject,
        ImplicitAnalysis,
        _Later,
        _ReadOnlyDict,
        _ReadOnlyList,
        _Results,
        _get_private_data,
    )
    from aerosandbox.optimization import Opti, OptiSol

    classes = _get_classes()
    encoded_objects = {}  # The dictionaries of the objects so far, by the `id()` of the object
    n_shared = 0

    def dtype_name(x, path: str) -> str:
        name = "str" if x.dtype.kind == "U" else x.dtype.name
        if name not in _DTYPES:
            raise TypeError(f"`{path}` has the NumPy data type `{x.dtype}`")
        return name

    def is_own_class(x) -> bool:
        return isinstance(x, type) and classes.get(x.__qualname__) is x

    def encode_key(key, path: str):
        if is_own_class(key):
            return {"$class": key.__qualname__}
        encoded = encode(key, f"{path} (a key)")
        if not _is_key(key):
            raise TypeError(f"`{path}` has a key of type `{type(key).__qualname__}`")
        return encoded

    def encode_named(name, x, path: str):
        """Encode the value of an attribute or option, which may be a spacing function."""
        if _is_place_for_function(name):
            for function_name, function in _FUNCTIONS.items():
                if x is function:
                    return {"$function": function_name}
        return encode(x, path)

    def encode_analysis(x, path: str):
        """Encode the attribute `Trim.analysis`."""
        if type(x) is functools.partial and isinstance(x.func, type):
            return {
                "$partial": encode_analysis(x.func, f"{path}.func"),
                "args": [encode(v, f"{path}.args[{i}]") for i, v in enumerate(x.args)],
                "keywords": {
                    k: encode_named(k, v, f"{path}.keywords[{k!r}]")
                    for k, v in x.keywords.items()
                },
            }
        if is_own_class(x) and _is_safe_analysis(x):
            return {"$class": x.__qualname__}
        if is_own_class(x) and x.__qualname__ in _CLASSES_THAT_RUN_PROGRAMS:
            raise TypeError(
                f"`{path}` is an analysis that runs another program (`{x.__qualname__}`)"
            )
        return encode(x, path)

    def encode(x, path: str):
        nonlocal n_shared

        if x is None or type(x) in (bool, int, float, str):
            return x

        if type(x) in (
            list,
            _ReadOnlyList,
        ):  # The second: in parts placed in airplane axes
            return [encode(v, f"{path}[{i}]") for i, v in enumerate(x)]

        if type(x) is tuple:
            return {"$tuple": [encode(v, f"{path}[{i}]") for i, v in enumerate(x)]}

        if type(x) in (
            dict,
            _Results,
            _ReadOnlyDict,
            _Later,
        ):  # Results are saved as a dictionary
            if all(type(k) is str and not k.startswith("$") for k in x):
                return {k: encode_named(k, v, f"{path}[{k!r}]") for k, v in x.items()}
            return {
                "$dict": [
                    [
                        encode_key(k, path),
                        encode_named(
                            k, v, f"{path}[{getattr(k, '__name__', repr(k))}]"
                        ),
                    ]
                    for k, v in x.items()
                ]
            }

        if type(x) is np.ndarray:
            return {
                "$array": x.tolist(),
                "dtype": dtype_name(x, path),
                "shape": list(x.shape),
            }

        if isinstance(x, np.generic):
            return {"$scalar": x.item(), "dtype": dtype_name(x, path)}

        if isinstance(x, AeroSandboxObject):
            if id(x) in encoded_objects:
                first = encoded_objects[id(x)]
                if "$id" not in first:
                    n_shared += 1
                    first["$id"] = n_shared
                return {"$ref": first["$id"]}

            name = type(x).__qualname__
            if not is_own_class(type(x)):
                raise TypeError(
                    f"`{path}` is a `{name}`, which is not one of AeroSandbox's own classes"
                )
            if name in _CLASSES_THAT_RUN_PROGRAMS:
                raise TypeError(
                    f"`{path}` is an analysis that runs another program (`{name}`)"
                )

            encoded = encoded_objects[id(x)] = {"$object": name}
            private = _get_private_data(type(x))
            for k, v in x.__dict__.items():
                if k == "_asb_metadata":
                    continue
                if not _is_attribute_name(k, type(x)):
                    raise TypeError(
                        f"`{path}.{k}` is not an attribute for data (it replaces a method or property of `{name}`, or "
                        f"has a special name)"
                    )
                if k.startswith("_") and k not in private:
                    raise TypeError(
                        f"`{path}.{k}` has an underscore, but it is none of the internal attributes that files hold of "
                        f"a `{name}` (its `_private_data`). For data of your own, name the attribute without the "
                        f"underscore"
                    )
                if isinstance(x, ImplicitAnalysis) and isinstance(v, (Opti, OptiSol)):
                    v = None  # As in `ImplicitAnalysis.save()`, for analyses within `obj`
                encoder = (
                    encode_analysis
                    if _is_place_for_analysis(k, type(x))
                    else functools.partial(encode_named, k)
                )
                encoded[k] = encoder(v, f"{path}.{k}")
            return encoded

        if type(x).__module__.startswith("cadquery.") and hasattr(x, "exportBrep"):
            from aerosandbox.geometry.part_shapes import _brep_text

            return {"$brep": _brep_text(x)}  # A solid of CadQuery, as in a `BRep`: exactly

        if is_symbolic(x):
            raise ValueError(  # noqa: TRY004  (The type is right, but it has no value yet)
                f"Cannot save this object, because `{path}` is known only after `opti.solve()`.\n"
                f"If it comes from an optimization problem, save the solved object: `sol(x).save()`."
            )
        if callable(x):
            raise TypeError(f"`{path}` is a function, a class, or another callable")
        raise TypeError(f"`{path}` is of type `{type(x).__qualname__}`")

    return (
        _to_text(
            {
                "format": "AeroSandbox",
                "format_version": FORMAT_VERSION,
                **metadata,
                "object": encode(obj, type(obj).__name__),
            }
        )
        + "\n"
    )


def _is_key(x) -> bool:
    """Return whether this can be a key of a dictionary in a file, besides classes."""
    if type(x) is tuple:
        return all(_is_key(v) for v in x)
    return x is None or type(x) in (bool, int, float, str) or isinstance(x, np.generic)


def _to_text(x, indent: int = 0) -> str:
    """Convert to JSON, with each list and dictionary on one line if it is short."""
    newline = "\n" + " " * indent
    if isinstance(x, dict):
        start, end = "{}"
        items = [f"{json.dumps(k)}: {_to_text(v, indent + 1)}" for k, v in x.items()]
    elif isinstance(x, list):
        start, end = "[]"
        if not any(isinstance(v, (dict, list)) for v in x):
            # The same result as below, but much faster for a long list of numbers
            line = json.dumps(x)
            if len(line) > 88:
                line = json.dumps(x, separators=(f",{newline} ", ": "))
                line = start + newline + " " + line[1:-1] + newline + end
            return line
        items = [_to_text(v, indent + 1) for v in x]
    else:
        return json.dumps(x)

    line = start + ", ".join(items) + end
    if len(line) <= 88 and "\n" not in line:
        return line
    return start + newline + " " + f",{newline} ".join(items) + newline + end


def loads(text: str | bytes) -> tuple[Any, dict[str, str]]:
    """
    Read the text of a `.asb` file. This runs no code from the file.

    Parameters
    ----------
    text : str | bytes
        The text.

    Returns
    -------
    tuple[AeroSandboxObject, dict[str, str]]
        The object, and the versions of the software that wrote the file.

    Raises
    ------
    ValueError
        If the text is not a valid `.asb` file, or if it needs a newer version of AeroSandbox.
    """
    from aerosandbox.common import (
        _get_derived_attributes,
        _get_private_data,
        _get_renamed,
        _make,
        _to_store,
    )

    classes = _get_classes()
    objects = {}  # The objects that are used in several places, by their `$id`

    def check(condition: bool, message: str) -> None:
        if not condition:
            raise ValueError(message)

    def get_class(x) -> type:
        """Get the class for `{"$class": name}`."""
        check(type(x) is dict and x.keys() == {"$class"}, "a class is expected")
        name = x["$class"]
        check(
            type(name) is str and name in classes,
            f"{name!r} is not a class of this version of AeroSandbox",
        )
        return classes[name]

    def decode_list(x) -> list:
        check(type(x) is list, "a list is expected")
        return [decode(v) for v in x]

    def decode_key(x):
        if type(x) is dict and "$class" in x:
            return get_class(x)
        key = decode(x)
        check(_is_key(key), "a dictionary has a key of a wrong type")
        return key

    def decode_named(name, x):
        """Decode the value of an attribute or option, which may be a spacing function."""
        if _is_place_for_function(name) and type(x) is dict and "$function" in x:
            check(x.keys() == {"$function"}, "a function has unknown parts")
            return _FUNCTIONS[x["$function"]]
        return decode(x)

    def decode_analysis(x):
        """Decode the attribute `Trim.analysis`."""
        if type(x) is dict and "$partial" in x:
            check(
                x.keys() == {"$partial", "args", "keywords"}
                and type(x["keywords"]) is dict,
                "an analysis has unknown or damaged options",
            )
            analysis = decode_analysis(x["$partial"])
            args = decode_list(x["args"])
            keywords = {k: decode_named(k, v) for k, v in x["keywords"].items()}
            check(isinstance(analysis, type), "options need an analysis")
            return functools.partial(analysis, *args, **keywords)
        if type(x) is dict and "$class" in x:
            cls = get_class(x)
            check(
                _is_safe_analysis(cls),
                f"`{cls.__qualname__}` is not an analysis, or it could run any program",
            )
            return cls
        return decode(x)

    def decode_object(x: dict):
        attributes = dict(x)
        cls = get_class({"$class": attributes.pop("$object")})
        name = cls.__qualname__
        check(
            name not in _CLASSES_THAT_RUN_PROGRAMS,
            f"it contains a `{name}` analysis, which could run any program",
        )
        check(not inspect.isabstract(cls), f"`{name}` is an abstract class")
        obj = _make(cls)

        if "$id" in attributes:
            id_ = attributes.pop("$id")
            check(type(id_) is int and id_ not in objects, "a `$id` is wrong")
            objects[id_] = obj

        # Files of AeroSandbox 4 have airplanes with lists of parts by kind; these go to the root of the tree of parts
        old_lists = [
            k for k in vars(cls).get("_parts_of_old_files", ()) if k in attributes
        ]
        if old_lists:
            check(
                "parts" not in attributes,
                "an airplane has both `parts` and lists of parts by kind",
            )
            lists = [attributes.pop(k) for k in old_lists]
            check(all(type(x) is list for x in lists), "a list of parts is expected")
            attributes["parts"] = [item for x in lists for item in x]

        # Files of AeroSandbox 4 name angles in degrees without `_deg`; files of earlier versions have values that are
        # now computed where they are used
        renamed = _get_renamed(cls)
        derived = _get_derived_attributes(cls)
        private = _get_private_data(cls)
        for k, v in attributes.items():
            if k in derived:
                continue
            k = renamed.get(k, k)
            check(
                _is_attribute_name(k, cls),
                f"{k!r} is not a valid attribute of `{name}`",
            )
            check(
                not k.startswith("_") or k in private,
                f"a `{name}` in it has the internal attribute {k!r}, which this version of AeroSandbox does not know: "
                f"the version that saved it stores a `{name}` otherwise",
            )
            # Not `setattr()`, which would call the setters of properties
            obj.__dict__[k] = _to_store(
                cls,
                k,
                decode_analysis(v)
                if _is_place_for_analysis(k, cls)
                else decode_named(k, v),
            )
        return obj

    def decode(x):
        """Decode any entry that is data."""
        if type(x) is list:
            return decode_list(x)
        if type(x) is not dict:  # A string, a number, True, False, or None
            return x
        if "$object" in x:
            return decode_object(x)
        if not any(k.startswith("$") for k in x):
            return {k: decode_named(k, v) for k, v in x.items()}

        keys = x.keys()
        if keys == {"$ref"}:
            check(type(x["$ref"]) is int and x["$ref"] in objects, "a `$ref` is wrong")
            return objects[x["$ref"]]
        if keys == {"$brep"}:
            check(type(x["$brep"]) is str, "a `$brep` is not text")
            from aerosandbox.geometry.part_shapes import _shape_from_brep_text

            return _shape_from_brep_text(x["$brep"])
        if keys == {"$tuple"}:
            return tuple(decode_list(x["$tuple"]))
        if keys == {"$dict"}:
            items = x["$dict"]
            check(
                type(items) is list
                and all(type(item) is list and len(item) == 2 for item in items),
                "the items of a dictionary are damaged",
            )
            result = {}
            for k, v in items:
                key = decode_key(k)
                result[key] = decode_named(key, v)
            return result
        if keys == {"$array", "dtype", "shape"} and x["dtype"] in _DTYPES:
            check(type(x["$array"]) is not dict, "an array is damaged")
            check(type(x["shape"]) is list, "the shape of an array is damaged")
            return np.array(x["$array"], dtype=x["dtype"]).reshape(x["shape"])
        if keys == {"$scalar", "dtype"} and x["dtype"] in _DTYPES:
            value = x["$scalar"]
            check(
                type(value) is str
                if x["dtype"] == "str"
                else type(value) in (bool, int, float),
                "a number is damaged",
            )
            return np.dtype(x["dtype"]).type(value)
        raise ValueError(
            f"it has an entry that is unknown, or in a wrong place, with the keys {list(x)}"
        )

    contents = json.loads(text)
    if contents.get("format") != "AeroSandbox":
        raise ValueError("it is not an AeroSandbox file")
    metadata = {k: str(contents.get(k)) for k in ("asb_version", "python_version")}
    check(type(contents["format_version"]) is int, "its format version is damaged")
    if contents["format_version"] > FORMAT_VERSION:
        raise ValueError(
            f"it was saved with AeroSandbox {metadata['asb_version']}, which has a newer file format. "
            f"Update AeroSandbox to read it"
        )
    x = contents["object"]
    check(
        type(x) is dict and "$object" in x, "it does not contain an AeroSandbox object"
    )
    return decode(x), metadata
