from aerosandbox._hidden import module_getattr
from aerosandbox.tools.pretty_plots.labellines.core import labelLines

__all__ = ["labelLines"]
__version__ = "0.4.3"

__getattr__ = module_getattr(
    __name__, {"labelLine": "aerosandbox.tools.pretty_plots.labellines.core._labelLine"}
)
