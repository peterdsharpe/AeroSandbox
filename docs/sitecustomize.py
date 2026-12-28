"""
For the pages as `build.py` runs them, which have this folder on their path: files of this repository that a page reads
from GitHub, as a reader's copy of its code does, come from this checkout instead, as in `check_code.py`. So they are
those of the commit that is built, and GitHub's limits on downloads ("503: Backend.max_conn reached") can't fail the
build.
"""

import urllib.request
from pathlib import Path

ON_GITHUB = "https://raw.githubusercontent.com/peterdsharpe/AeroSandbox/HEAD/"
REPOSITORY = Path(__file__).resolve().parent.parent
_urlopen = urllib.request.urlopen


def urlopen(url, *args, **kwargs):
    address = url.full_url if isinstance(url, urllib.request.Request) else url
    if isinstance(address, str) and address.startswith(ON_GITHUB):
        url = (REPOSITORY / address.removeprefix(ON_GITHUB)).as_uri()
    return _urlopen(url, *args, **kwargs)


urllib.request.urlopen = urlopen
