"""Moved to `aerosandbox.tools._python.importing`, which is not part of the API of AeroSandbox."""

from aerosandbox._renamed import module_getattr

__getattr__ = module_getattr(globals(), moved_to="aerosandbox.tools._python.importing")
