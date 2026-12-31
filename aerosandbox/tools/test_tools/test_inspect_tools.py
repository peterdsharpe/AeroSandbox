import inspect
from pathlib import Path

import numpy as np
import pytest

import aerosandbox as asb
from aerosandbox.tools._inspect_tools import (
    codegen,
    get_caller_source_code,
    get_caller_source_location,
    get_function_argument_names_from_source_code,
    get_source_code_from_location,
)


def test_function_argument_names_from_source_code():
    tests = {  # Pairs of {input: expected_output}
        "f(a, b)": ["a", "b"],
        "f(a,b)": ["a", "b"],
        "f(\na,\nb)": ["a", "b"],
        "g = f(a, b)": ["a", "b"],
        "g.h = f(a, b)": ["a", "b"],
        "g.h() = f(a, b)": ["a", "b"],
        "g.h(i=j) = f(a, b)": ["a", "b"],
        "f(a, b) + g(h)": ["a", "b"],
        "f(a: int, b: MyType())": ["a", "b"],
        "f(a, b).g(c, d)": ["a", "b"],
        "f(a(b), c)": ["a(b)", "c"],
        "f(a(b,c), d)": ["a(b,c)", "d"],
        "f({a:b}, c)": ["{a:b}", "c"],
        "f(a[b], c)": ["a[b]", "c"],
        "f(a[1:2], b)": ["a[1:2]", "b"],
        "f(a[i, j], b)": ["a[i, j]", "b"],
        "f(y[0:5], x)": ["y[0:5]", "x"],
        "f(lambda t: t**2, b)": ["lambda t: t**2", "b"],
        "f(key=lambda t: t[0], b=2)": ["key=lambda t: t[0]", "b=2"],
        "f(a: dict[str, int], b)": ["a", "b"],
        "f({a:b, c:d}, e)": ["{a:b, c:d}", "e"],
        "f({a:b,\nc:d}, e)": ["{a:b,c:d}", "e"],
        "f(dict(a=b,c=d), e)": ["dict(a=b,c=d)", "e"],
        "f(a=1, b=2)": ["a=1", "b=2"],
        "f()": [""],
        "f(a, [i for i in l])": ["a", "[i for i in l]"],
        "f(incomplete, ": ValueError,
        "3 + 5": ValueError,
        "": ValueError,
    }

    for input, expected_output in tests.items():
        ### If you're expecting an error, make sure it gets raised
        if inspect.isclass(expected_output) and issubclass(expected_output, Exception):
            with pytest.raises(expected_output):
                get_function_argument_names_from_source_code(input)

        ### If you're expecting a specific output, make sure you get that
        else:
            assert (
                get_function_argument_names_from_source_code(input) == expected_output
            )


def test_caller_source_location():
    def inner(stacklevel):
        return get_caller_source_location(stacklevel=stacklevel)

    def outer(stacklevel):
        return inner(stacklevel)  # Level 2

    filename, line, code = outer(2)
    assert (filename.name, code.strip()) == (
        "test_inspect_tools.py",
        "return inner(stacklevel)  # Level 2",
    )
    assert Path(filename).read_text().splitlines()[line - 1] + "\n" == code
    with pytest.raises(ValueError, match="truncate_stacklevel=True"):
        get_caller_source_location(10**6, truncate_stacklevel=False)


def test_source_code_of_calls_over_several_lines():
    # fmt: off
    code = get_caller_source_code(
        stacklevel=1,
    )
    # fmt: on
    assert code.startswith("    code = get_caller_source_code(\n")
    assert code.endswith("    )\n") and code.count("\n") == 3

    with pytest.raises(FileNotFoundError):
        get_source_code_from_location("nope.py", 1, "f(")


def test_codegen_builtins():
    for x in [
        1,
        1.0,
        "hello",
        True,
        None,
        [1, 2, 3],
        (1, 2, 3),
        {1, 2, 3},
        {1: 2, 3: 4},
        dict(cat=1, dog=2),
        [1, 2, [3, 4, [5, 6]]],
    ]:
        code, imports = codegen(x)
        namespace: dict = {}
        for import_str in imports:
            exec(import_str, namespace)
        assert eval(code, namespace) == x


def test_codegen_numpy():
    import numpy as _np  # doing this to hide the import from the codegen function

    for x in [
        _np.array([1, 2, 3]),
        _np.arange(10),
        _np.arange(12).reshape(3, 4),
    ]:
        code, imports = codegen(x)
        namespace: dict = {}
        for import_str in imports:
            exec(import_str, namespace)
        assert (eval(code, namespace) == x).all()


@pytest.mark.parametrize(
    "x",
    [
        np.int64(3),
        np.float64(0.1),
        np.float32(0.1),
        np.bool_(True),
        float("nan"),
        -float("inf"),
        [np.float64(1.5), float("inf")],
        np.array([0.1, 1 / 3, np.pi * 1e-10]),
        np.array([1.0, np.nan, -np.inf]),
        np.array([0.1, 0.2], dtype=np.float32),
        np.array([True, False]),
        np.array([], dtype=int),
        np.random.default_rng(0).random((40, 60)),
    ],
    ids=lambda x: str(type(x).__name__),
)
def test_codegen_reproduces_numpy_values_exactly(x):
    code, imports = codegen(x)
    assert imports <= {"import numpy as np"}
    result = eval(code, {"np": np} if imports else {})
    np.testing.assert_array_equal(result, x)
    if isinstance(x, np.ndarray):
        assert result.dtype == x.dtype


def test_codegen_of_objects():
    """A small airplane part, that is written as code, and read again."""
    wing = asb.Wing(
        name="Wing",
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, y, 0], chord=1 - y / 9, twist_deg=y) for y in (0, 4)
        ],
    )
    code, imports = codegen(wing)
    namespace = {}
    exec("\n".join(imports), namespace)
    result = eval(code, namespace)
    assert isinstance(result, asb.Wing)
    assert (result.name, result.span()) == ("Wing", wing.span())
    assert result.xsecs[1].chord == wing.xsecs[1].chord
    assert result.xsecs[1].twist_deg == 4  # An argument given by name only


@pytest.mark.parametrize("x", [[], (), {}, set(), {1: ()}], ids=str)
def test_codegen_of_empty_containers(x):
    code, imports = codegen(x)
    assert eval(code) == x and type(eval(code)) is type(x)
    assert not imports
