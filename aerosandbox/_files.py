"""Paths of the files that AeroSandbox writes and reads where you tell it."""

import os
from pathlib import Path
from typing import TypeVar, overload

_Other = TypeVar("_Other")


def _path(path: str | os.PathLike) -> Path:
    """The path of a file as a user means it: "~/runs/v3.npz" is in their home folder, as in a shell."""
    return Path(path).expanduser()


@overload
def _to_write(path: str | os.PathLike) -> Path: ...
@overload
def _to_write(path: _Other) -> _Other: ...
def _to_write(path):
    """
    The path of a file to write, with its folders made where they are missing: `sol.save("runs/v3.npz")` on a first run
    makes "runs", as a user expects. What is no path, such as an `io.BytesIO`, is returned as it is.
    """
    if not isinstance(path, (str, os.PathLike)):
        return path
    path = _path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _npz(path: Path) -> Path:
    """The file of a record or a checkpoint: with ".npz" added if it has no such suffix, as `numpy.savez()` adds it."""
    return path if path.suffix == ".npz" else path.with_name(f"{path.name}.npz")


def _npz_to_read(path: Path) -> Path:
    """The record or checkpoint that `path` names: the file itself, else the one with ".npz" added, as they are saved."""
    return path if path.is_file() or not _npz(path).is_file() else _npz(path)
