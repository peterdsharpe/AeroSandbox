from aerosandbox._renamed import module_getattr
from aerosandbox.tools._pretty_plots.labellines.core import labelLines as labelLines

__all__ = ["labelLines"]
__version__ = "0.4.3"

__getattr__ = module_getattr(
    globals(), {"labelLine": "aerosandbox.tools._pretty_plots.labellines.core._labelLine"}
)
