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
* `{"$dict": [[key, value], ...]}`: a dictionary with other keys.
* `{"$class": "AeroBuildup"}`: a class of AeroSandbox objects. `AVL`, `MSES`, and `XFoil`, which run
  another program, can only be keys of a dictionary (as in `analysis_specific_options`).
* `{"$partial": {"$class": "LiftingLine"}, "args": [...], "keywords": {...}}`: an analysis with
  options, from `functools.partial()`.
* `{"$function": "cosspace"}`: one of the spacing functions in `aerosandbox.numpy`.

Nothing in a file can run code. Reading one looks up names in fixed lists, creates objects without
calling their `__init__()`, and imports nothing that the file names. Keep it like that.
"""

import functools
import importlib
import json
from typing import Any

import casadi as cas
import numpy as np

from aerosandbox.numpy import cosspace, geomspace, linspace, logspace, sinspace

# Increase this if older versions of AeroSandbox cannot read the new files.
FORMAT_VERSION = 1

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
    "aerosandbox.aerodynamics.aero_2D.IBL2",
    "aerosandbox.aerodynamics.aero_3D.linear_potential_flow",
    "aerosandbox.atmosphere.thermodynamics.gas",
    "aerosandbox.library.gust_pitch_control",
    "aerosandbox.structures.tube_spar_bending",
]

# These analyses run a program, and the command is one of their attributes. A file with such an
# object could name any program.
_CLASSES_THAT_RUN_PROGRAMS = ("AVL", "MSES", "XFoil")


def _get_classes() -> dict[str, type]:
    """Return all classes of AeroSandbox objects that are part of AeroSandbox, by qualified name."""
    from aerosandbox.common import AeroSandboxObject

    for module in _OTHER_MODULES:
        importlib.import_module(module)

    classes = {}

    def add(cls):
        if cls.__module__.split(".")[0] == "aerosandbox":
            classes[cls.__qualname__] = cls
        for subclass in cls.__subclasses__():
            add(subclass)

    add(AeroSandboxObject)
    return classes


def _is_analysis(x) -> bool:
    """Return whether `x` is a class of analyses, such as `AeroBuildup`."""
    from aerosandbox.common import ExplicitAnalysis, ImplicitAnalysis

    return isinstance(x, type) and issubclass(x, (ExplicitAnalysis, ImplicitAnalysis))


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
    from aerosandbox.common import AeroSandboxObject, ImplicitAnalysis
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
        return encode(key, f"{path} (a key)")

    def encode(x, path: str):
        nonlocal n_shared

        if x is None or type(x) in (bool, int, float, str):
            return x

        if type(x) is list:
            return [encode(v, f"{path}[{i}]") for i, v in enumerate(x)]

        if type(x) is tuple:
            return {"$tuple": [encode(v, f"{path}[{i}]") for i, v in enumerate(x)]}

        if type(x) is dict:
            if all(type(k) is str and not k.startswith("$") for k in x):
                return {k: encode(v, f"{path}[{k!r}]") for k, v in x.items()}
            return {
                "$dict": [
                    [
                        encode_key(k, path),
                        encode(v, f"{path}[{getattr(k, '__name__', repr(k))}]"),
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
            for k, v in x.__dict__.items():
                if k.startswith("$"):
                    raise TypeError(f"`{path}` has an attribute named `{k}`")
                if isinstance(x, ImplicitAnalysis) and isinstance(v, (Opti, OptiSol)):
                    v = None  # As in `ImplicitAnalysis.save()`, for analyses within `obj`
                if k != "_asb_metadata":
                    encoded[k] = encode(v, f"{path}.{k}")
            return encoded

        if is_own_class(x):
            name = x.__qualname__
            if name in _CLASSES_THAT_RUN_PROGRAMS:
                raise TypeError(
                    f"`{path}` is the class of an analysis that runs another program (`{name}`)"
                )
            return {"$class": name}

        if type(x) is functools.partial and _is_analysis(x.func):
            return {
                "$partial": encode(x.func, f"{path}.func"),
                "args": encode(list(x.args), f"{path}.args"),
                "keywords": encode(x.keywords, f"{path}.keywords"),
            }

        for name, function in _FUNCTIONS.items():
            if x is function:
                return {"$function": name}

        if isinstance(x, (cas.MX, cas.SX)):
            raise ValueError(  # noqa: TRY004  (The type is right, but it has no value yet)
                f"Cannot save this object, because `{path}` is a CasADi expression, not a number.\n"
                f"If it comes from an optimization problem, save the solved object: `sol(x).save()`."
            )
        if callable(x):
            raise TypeError(f"`{path}` is a function or another callable")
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
    from aerosandbox.common import AeroSandboxObject

    classes = _get_classes()
    objects = {}  # The objects that are used in several places, by their `$id`

    def get_class(name) -> type:
        if name not in classes:
            raise ValueError(f"{name!r} is not a class of this version of AeroSandbox")
        return classes[name]

    def check_runs_no_program(cls: type) -> None:
        if cls.__qualname__ in _CLASSES_THAT_RUN_PROGRAMS:
            raise ValueError(
                f"it contains a `{cls.__qualname__}` analysis, which could run any program"
            )

    def decode_key(key):
        if isinstance(key, dict) and key.keys() == {"$class"}:
            return get_class(key["$class"])
        return decode(key)

    def decode(x):
        if isinstance(x, list):
            return [decode(v) for v in x]

        if not isinstance(x, dict):
            return x

        if "$object" in x:
            attributes = dict(x)
            cls = get_class(attributes.pop("$object"))
            check_runs_no_program(cls)
            obj = cls.__new__(cls)
            if "$id" in attributes:
                objects[attributes.pop("$id")] = obj
            for k in attributes:
                if k.startswith("$"):
                    raise ValueError(f"{k!r} is not a valid attribute")
            # Not `setattr()`, which would call the setters of properties
            obj.__dict__.update({k: decode(v) for k, v in attributes.items()})
            return obj

        if not any(k.startswith("$") for k in x):
            return {k: decode(v) for k, v in x.items()}

        keys = x.keys()
        if keys == {"$ref"}:
            return objects[x["$ref"]]
        if keys == {"$tuple"}:
            return tuple(decode(v) for v in x["$tuple"])
        if keys == {"$dict"}:
            return {decode_key(k): decode(v) for k, v in x["$dict"]}
        if keys == {"$class"}:
            cls = get_class(x["$class"])
            check_runs_no_program(cls)
            return cls
        if keys == {"$partial", "args", "keywords"}:
            func = decode(x["$partial"])
            if not _is_analysis(func):
                raise ValueError("it has options for something that is not an analysis")
            return functools.partial(func, *decode(x["args"]), **decode(x["keywords"]))
        if keys == {"$function"}:
            return _FUNCTIONS[x["$function"]]
        if keys == {"$array", "dtype", "shape"} and x["dtype"] in _DTYPES:
            return np.array(x["$array"], dtype=x["dtype"]).reshape(x["shape"])
        if keys == {"$scalar", "dtype"} and x["dtype"] in _DTYPES:
            return np.dtype(x["dtype"]).type(x["$scalar"])
        raise ValueError(f"it has an unknown kind of entry, with the keys {list(x)}")

    contents = json.loads(text)
    if contents.get("format") != "AeroSandbox":
        raise ValueError("it is not an AeroSandbox file")
    metadata = {k: str(contents.get(k)) for k in ("asb_version", "python_version")}
    if contents["format_version"] > FORMAT_VERSION:
        raise ValueError(
            f"it was saved with AeroSandbox {metadata['asb_version']}, which has a newer file format. "
            f"Update AeroSandbox to read it"
        )
    obj = decode(contents["object"])
    if not isinstance(obj, AeroSandboxObject):
        raise ValueError("it does not contain an AeroSandbox object")  # noqa: TRY004
    return obj, metadata
