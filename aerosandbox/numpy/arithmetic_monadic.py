"""Gone in AeroSandbox 5.0: import these functions from `aerosandbox.numpy`."""

from aerosandbox import _version5
from aerosandbox.numpy._arithmetic_monadic import *  # noqa: F403
from aerosandbox.numpy._determine_type import is_casadi_type  # noqa: F401 (As in AeroSandbox 4.5)

_MESSAGE = "The module `aerosandbox.numpy.arithmetic_monadic` is gone in AeroSandbox 5.0: import its functions from `aerosandbox.numpy`."
_version5.warn(_MESSAGE)
