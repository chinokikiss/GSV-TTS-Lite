"""Resolution of audio inputs for the API handlers.

Local paths are confined to a configured reference-audio root. By default, the API
allows files under the project's `examples/` directory; set
`GSV_REFERENCE_AUDIO_ROOT` to an existing directory for a separate reference library.
Remote URLs go through :mod:`API.secure_download` only when `GSV_ALLOW_REMOTE_AUDIO`
is truthy; otherwise they are rejected before any socket is opened. Downloaded files
live in a per-request temporary directory owned by :class:`AudioSession`.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import AsyncGenerator
from contextlib import aclosing
from pathlib import Path
from typing import TypeVar

from fastapi import HTTPException

from API import secure_download
from API.path_safety import is_network_or_device_path

_T = TypeVar("_T")

REMOTE_AUDIO_ENV = "GSV_ALLOW_REMOTE_AUDIO"
REFERENCE_AUDIO_ROOT_ENV = "GSV_REFERENCE_AUDIO_ROOT"
_LOCAL_AUDIO_ERROR = (
    "Audio file is not available within the configured reference audio root"
)


def remote_audio_enabled() -> bool:
    return os.environ.get(REMOTE_AUDIO_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def remote_audio_policy() -> secure_download.RemoteAudioPolicy:
    return secure_download.RemoteAudioPolicy()


def reference_audio_root(base=None) -> Path:
    """Return the canonical, existing root under which local reference files are allowed."""
    configured = os.environ.get(REFERENCE_AUDIO_ROOT_ENV, "").strip()
    candidate = (
        Path(configured).expanduser()
        if configured
        else Path(base).expanduser()
        if base is not None
        else Path(__file__).resolve().parents[1] / "examples"
    )
    try:
        if is_network_or_device_path(candidate):
            raise ValueError("network or device path")
        root = candidate.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(500, "Configured reference audio root is not available") from exc
    if not root.is_dir():
        raise HTTPException(500, "Configured reference audio root is not a directory")
    return root


def local_audio(value, base=None):
    """Resolve a local reference file without allowing traversal or symlink escape."""
    if is_network_or_device_path(value):
        raise HTTPException(400, _LOCAL_AUDIO_ERROR)
    root = reference_audio_root(base)
    try:
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved = candidate.resolve(strict=True)
        # resolve() follows symlinks; checking the canonical target prevents a link
        # inside the allowed tree from exposing a file outside it.
        resolved.relative_to(root)
        if not resolved.is_file():
            raise ValueError("not a regular file")
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        # Keep missing and out-of-root paths indistinguishable; do not expose local paths
        # or create a filesystem-existence oracle in the HTTP response.
        raise HTTPException(400, _LOCAL_AUDIO_ERROR) from exc
    return str(resolved)


class AudioSession:
    """Per-request resolver and owner of downloaded reference-audio resources."""

    def __init__(self, base=None, *, enabled: bool | None = None, fetch=None, policy=None):
        self.base = base
        self._enabled = enabled
        self._fetch = fetch
        self._policy = policy
        self._temp_dir: tempfile.TemporaryDirectory | None = None

    def _workdir(self) -> str:
        if self._temp_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(
                prefix="gsv_remote_",
                ignore_cleanup_errors=True,
            )
        return self._temp_dir.name

    async def resolve(self, value: str) -> str:
        if not secure_download.is_remote(value):
            return local_audio(value, self.base)
        enabled = self._enabled if self._enabled is not None else remote_audio_enabled()
        if not enabled:
            raise HTTPException(400, "Remote audio inputs are disabled on this server")
        policy = self._policy or remote_audio_policy()
        fetch = self._fetch or secure_download.fetch_audio
        try:
            fetched = await fetch(value, policy=policy, download_dir=self._workdir())
        except secure_download.RemoteAudioError as exc:
            # Policy denials and transport failures intentionally share one public shape.
            # The reason stays in the server log; the caller only sees 502 + a correlation id.
            raise HTTPException(
                502, f"remote audio unavailable (ref: {exc.correlation_id})"
            ) from exc
        return fetched.path

    def cleanup(self) -> None:
        temp_dir, self._temp_dir = self._temp_dir, None
        if temp_dir is not None:
            temp_dir.cleanup()

    async def manage_stream(self, source: AsyncGenerator[_T, None]) -> AsyncGenerator[_T, None]:
        """Keep downloaded inputs alive until a response stream finishes or is cancelled."""
        try:
            async with aclosing(source):
                async for item in source:
                    yield item
        finally:
            self.cleanup()

    async def __aenter__(self) -> "AudioSession":
        return self

    async def __aexit__(self, *exc) -> None:
        self.cleanup()
