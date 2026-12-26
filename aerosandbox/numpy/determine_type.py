"""Gone in AeroSandbox 5.0: import these functions from `aerosandbox.numpy`."""

from aerosandbox import _version5
from aerosandbox.numpy._determine_type import *  # noqa: F403

_MESSAGE = "The module `aerosandbox.numpy.determine_type` is gone in AeroSandbox 5.0: import its functions from `aerosandbox.numpy`."
_version5.warn(_MESSAGE)
