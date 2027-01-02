import json
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

import aerosandbox.tools._python.importing as importing_module
from aerosandbox.tools._python.execution import run_all_python_files


def test_lazy_import():
    from aerosandbox.tools._python.importing import lazy_import

    json_module = lazy_import("json")
    assert json_module.dumps({"a": 1}) == '{"a": 1}'


def test_lazy_import_keeps_a_loaded_module():
    """It used to replace the module by a second copy, whose classes are other ones."""
    import aerosandbox as asb

    assert importing_module.lazy_import("aerosandbox") is asb
    assert sys.modules["aerosandbox"] is asb


def test_lazy_import_of_a_missing_module(monkeypatch):
    """It raised an AttributeError about `None`."""
    import importlib.machinery
    import importlib.util

    with pytest.raises(ModuleNotFoundError, match="no_such_module"):
        importing_module.lazy_import("no_such_module")
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: importlib.machinery.ModuleSpec(name, None),
    )
    with pytest.raises(ImportError, match="No loader"):
        importing_module.lazy_import("no_loader")
    assert "no_loader" not in sys.modules


def test_lazy_import_standalone():
    """
    `importlib.util` is a submodule that a bare `import importlib` does not
    load; the module must import it explicitly rather than relying on some
    other package having loaded it transitively. Verified by executing the
    module source in a fresh interpreter (where nothing else has imported
    importlib.util) and calling lazy_import().
    """
    module_path = Path(importing_module.__file__)

    test_code = (
        "source = open(r'''{path}''').read()\n"
        "namespace = {{}}\n"
        "exec(source, namespace)\n"
        "json_module = namespace['lazy_import']('json')\n"
        "assert json_module.dumps({{'a': 1}}) == '{{\"a\": 1}}'\n"
    ).format(path=module_path)

    result = subprocess.run(
        [sys.executable, "-c", test_code],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_convert_ipynb_to_py_non_ascii(tmp_path):
    """
    .ipynb files are UTF-8 by specification; conversion should handle
    non-ASCII content regardless of the platform's default encoding.
    """
    from aerosandbox.tools._python.io import convert_ipynb_to_py

    notebook = {
        "cells": [
            {
                "cell_type": "code",
                "source": ["alpha_deg = 5  # Angle of attack α [°]\n"],
            },
            {
                "cell_type": "markdown",
                "source": ["# Some text\n"],
            },
        ]
    }

    input_file = tmp_path / "notebook.ipynb"
    output_file = tmp_path / "notebook.py"
    input_file.write_text(json.dumps(notebook), encoding="utf-8")

    convert_ipynb_to_py(input_file, output_file)

    output = output_file.read_text(encoding="utf-8")
    assert "α [°]" in output
    assert "Some text" not in output  # Markdown cells are skipped


def test_run_all_python_files(tmp_path, capsys, monkeypatch):
    """It runs scripts and notebooks, also in subfolders, but nothing that is called "ignore"."""
    monkeypatch.setattr(sys, "path", sys.path.copy())
    log = tmp_path / "log.txt"
    code = f"open({str(log)!r}, 'a').write(__name__ + ' ')\n"
    folder = tmp_path / "scripts"
    (folder / "sub").mkdir(parents=True)
    (folder / "asb_test_script.py").write_text(code)
    (folder / "sub" / "asb_test_other.py").write_text(code)
    (folder / "asb_test_ignore.py").write_text(code)
    (folder / "notes.txt").write_text(code)
    notebook = {"cells": [{"cell_type": "code", "source": [code]}]}
    (folder / "sub" / "asb_test_notebook.ipynb").write_text(json.dumps(notebook))

    run_all_python_files(folder)
    names = {"asb_test_script", "asb_test_other", "asb_test_notebook"}
    try:
        assert set(log.read_text().split()) == names
    finally:
        for name in names:
            sys.modules.pop(name, None)
    assert "asb_test_script.py" in capsys.readouterr().out


def test_old_addresses_of_hidden_names():
    """Names of 4.6 that 5.0 gives an underscore still work, with a warning that names the new address."""
    from aerosandbox.tools._python import execution
    from aerosandbox.tools import string_formatting
    import aerosandbox.library.power_nuclear_rtg as rtg

    with pytest.warns(DeprecationWarning, match=r"is now `aerosandbox\.tools\._python\.run_python_file`"):
        from aerosandbox.tools.python import run_python_file
    assert run_python_file is execution.run_python_file
    with pytest.warns(DeprecationWarning, match="_hash_string"):
        assert string_formatting.hash_string is string_formatting._hash_string
    with pytest.warns(DeprecationWarning, match="_c`"):
        assert rtg.c == 299792458
    with pytest.raises(AttributeError, match="no attribute 'lazy'"):
        string_formatting.lazy

    # Old addresses of modules, also in pickles of 4.6
    import aerosandbox.tools.python.io as old_io

    with pytest.warns(DeprecationWarning, match=r"is now `aerosandbox\.tools\._python\.io\.convert_ipynb_to_py`"):
        old_io.convert_ipynb_to_py
    with pytest.raises(AttributeError):
        old_io.no_such_function
    with pytest.warns(DeprecationWarning, match=r"_python\.importing\.lazy_import`"):
        assert pickle.loads(b"caerosandbox.tools.python.importing\nlazy_import\n.") is importing_module.lazy_import
    with pytest.warns(DeprecationWarning, match=r"labellines\.core\._labelLine`"):
        from aerosandbox.tools.pretty_plots.labellines.core import labelLine  # noqa: F401  # ty: ignore[import-not-found]  # A path of 4.x, made when `pretty_plots` is imported
    with pytest.warns(DeprecationWarning, match=r"_utilities\.natural_univariate_spline\.NaturalUnivariateSpline`"):
        from aerosandbox.tools.pretty_plots.utilities.natural_univariate_spline import NaturalUnivariateSpline  # noqa: F401  # ty: ignore[import-not-found]  # A path of 4.x, made when `pretty_plots` is imported
