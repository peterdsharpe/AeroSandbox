from pathlib import Path
import importlib
import sys
import os
from aerosandbox.tools._python.io import convert_ipynb_to_py


def run_python_file(path: Path) -> None:
    """
    Execute a Python file from a path.

    Parameters
    ----------
    path : Path
        File path.

    Returns
    -------
    None
    """
    sys.path.append(str(path.parent))
    importlib.invalidate_caches()  # The file can be newer than Python's cached listing of its folder.
    __import__(path.with_suffix("").name)


def run_all_python_files(path: Path, recursive=True, verbose=True) -> None:
    """
    Execute all Python files and Jupyter Notebooks in a directory.

    Parameters
    ----------
    path : Path
        A Path-type object (Path from built-in pathlib) representing a filepath.
    recursive
        Executes recursively (e.g., searches all subfolders too).
    verbose
        If True, prints progress as files and directories are processed.

    Returns
    -------
    None
    """
    # Exclusions:
    if path == Path(os.path.abspath(__file__)):  # Don't run this file
        return
    if (
        "ignore" in str(path).lower()
    ):  # Don't run any file or folder with the word "ignore" in the name.
        return

    if path.is_file():
        ### Run the file if it's a Python file
        if path.suffix == ".py":
            if verbose:
                print(f"##### Running file: {path}")
            run_python_file(path)

        ### Run the file if it's a Jupyter notebook
        if path.suffix == ".ipynb":
            if verbose:
                print(f"##### Converting file: {path}")
            notebook = path
            python_file = path.with_suffix(".py")

            convert_ipynb_to_py(notebook, python_file)

            run_all_python_files(python_file, recursive=False, verbose=verbose)

    elif path.is_dir() and recursive:
        if verbose:
            print(f"##### Opening directory: {path}")
        for subpath in path.iterdir():
            run_all_python_files(subpath, recursive=recursive, verbose=verbose)
