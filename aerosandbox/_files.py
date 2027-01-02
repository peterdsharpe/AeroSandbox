"""Paths of the files that AeroSandbox writes where you tell it."""

import os
from pathlib import Path


def _to_write(path: str | os.PathLike) -> Path:
    """
    The path of a file to write, with its folders made where they are missing: `sol.save("runs/v3.npz")` on a first run
    makes "runs", as a user expects.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
