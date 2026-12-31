"""Moved to `aerosandbox.tools._inspect_tools`, which is not part of the API of AeroSandbox."""

from aerosandbox._hidden import module_getattr

__getattr__ = module_getattr(
    __name__,
    {
        name: f"aerosandbox.tools._inspect_tools.{name}"
        for name in (
            "get_caller_source_location",
            "get_source_code_from_location",
            "get_caller_source_code",
            "get_function_argument_names_from_source_code",
            "codegen",
        )
    },
)
