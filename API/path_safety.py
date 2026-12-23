"""Reject Windows network/device namespace paths before any filesystem call.

``Path.resolve()`` / ``exists()`` can itself touch the filesystem. On Windows a UNC path
such as ``\\\\server\\share\\file`` is resolved by the network redirector, so a later
containment check is too late: the network access may already have happened. All checks
here are lexical (``PureWindowsPath``) and run before ``Path`` operations.

Windows accepts both ``\\`` and ``/`` as separators, so prefix matching is not enough:
``\\/server\\share`` and ``/\\server\\share`` are both UNC paths to Windows.
"""

from __future__ import annotations

from os import PathLike
from pathlib import PureWindowsPath
from typing import Union

PathValue = Union[str, bytes, PathLike[str], PathLike[bytes]]

_DEVICE_NAMES = {"device", "global??", "??"}


def is_network_or_device_path(value: PathValue) -> bool:
    """True for UNC paths and Windows device/namespace paths."""
    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8", "surrogateescape")
        except UnicodeDecodeError:
            return True
    else:
        text = str(value)
    if "\x00" in text:
        return True

    windows_path = PureWindowsPath(text)
    # UNC shares and the \\?\ / \\.\ device namespaces all end up with a drive
    # beginning with two separators after Windows lexical normalisation.
    if windows_path.drive.startswith(("\\\\", "//")):
        return True
    parts = [part.lower() for part in windows_path.parts if part not in {"\\", "/"}]
    return bool(parts and parts[0] in _DEVICE_NAMES)
