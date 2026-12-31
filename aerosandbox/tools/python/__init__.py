"""Moved to `aerosandbox.tools._python`, which is not part of the API of AeroSandbox."""

from aerosandbox._hidden import module_getattr

__getattr__ = module_getattr(
    __name__,
    {
        "convert_ipynb_to_py": "aerosandbox.tools._python.io.convert_ipynb_to_py",
        "run_python_file": "aerosandbox.tools._python.execution.run_python_file",
        "run_all_python_files": "aerosandbox.tools._python.execution.run_all_python_files",
        "lazy_import": "aerosandbox.tools._python.importing.lazy_import",
    },
)
