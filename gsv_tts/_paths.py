"""Filesystem containment helpers for model directories.

Model directories are loaded from the configured ``--models_dir``. The directory path
itself is validated by ``API.api.weight_path``; these helpers make sure the files the
loader opens inside that directory cannot escape it through a symlink or junction.
"""

from __future__ import annotations

from pathlib import Path


class ModelPathError(ValueError):
    """A model-directory entry is missing or resolves outside the directory."""


def contained_file(root_dir, *parts: str) -> str:
    """Return the canonical path of a regular file that stays inside *root_dir*."""
    try:
        root = Path(root_dir).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ModelPathError("model directory is not available") from exc
    if not root.is_dir():
        raise ModelPathError("model path is not a directory")
    try:
        target = root.joinpath(*parts).resolve(strict=True)
        target.relative_to(root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ModelPathError("model directory entry escapes or is missing") from exc
    if not target.is_file():
        raise ModelPathError("model directory entry is not a regular file")
    return str(target)
