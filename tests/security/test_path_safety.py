"""Windows network/device path rejection before filesystem resolution."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from API import api as api_module  # noqa: E402
from API import audio_inputs  # noqa: E402
from API.path_safety import is_network_or_device_path  # noqa: E402


@pytest.mark.parametrize(
    "value",
    [
        r"\\server\share\file.wav",
        r"//server/share/file.wav",
        r"\\/server\share\file.wav",
        r"\/server\share\file.wav",
        r"/\server\share\file.wav",
        r"\\?\C:\Windows\win.ini",
        r"//?/C:/Windows/win.ini",
        r"\\?\UNC\server\share\file.wav",
        r"\\.\PhysicalDrive0",
        r"//./PhysicalDrive0",
        r"\\.\PIPE\foo",
        r"\Device\HarddiskVolume1",
        r"\GLOBAL??\C:\Windows\win.ini",
        r"GLOBAL??\C:\Windows\win.ini",
        r"\??\C:\Windows\win.ini",
        "C:\\safe\\file\x00.wav",
    ],
)
def test_network_and_device_paths_are_detected(value):
    assert is_network_or_device_path(value)


@pytest.mark.parametrize("value", ["AnAn.ogg", "nested/voice.wav", "C:/models/voice.ckpt"])
def test_normal_local_paths_are_not_rejected(value):
    assert not is_network_or_device_path(value)


def test_local_audio_rejects_unc_before_resolving(monkeypatch, tmp_path):
    root = (tmp_path / "refs").resolve()
    root.mkdir()
    monkeypatch.setattr(audio_inputs, "reference_audio_root", lambda base=None: root)

    def forbidden_resolve(self, *args, **kwargs):
        raise AssertionError("filesystem resolution must not run for a network path")

    monkeypatch.setattr(Path, "resolve", forbidden_resolve)
    with pytest.raises(HTTPException) as excinfo:
        audio_inputs.local_audio(r"\\server\share\voice.wav", root)
    assert excinfo.value.status_code == 400


def test_weight_path_rejects_unc_before_resolving(monkeypatch, tmp_path):
    root = (tmp_path / "models").resolve()
    root.mkdir()
    monkeypatch.setattr(api_module, "models_root", lambda: root)

    def forbidden_resolve(self, *args, **kwargs):
        raise AssertionError("filesystem resolution must not run for a network path")

    monkeypatch.setattr(Path, "resolve", forbidden_resolve)
    with pytest.raises(ValueError):
        api_module.weight_path(r"\\server\share\voice.ckpt")


def test_configured_reference_root_cannot_be_unc(monkeypatch, tmp_path):
    monkeypatch.setenv("GSV_REFERENCE_AUDIO_ROOT", r"\\server\share\references")

    def forbidden_resolve(self, *args, **kwargs):
        raise AssertionError("filesystem resolution must not run for a network path")

    monkeypatch.setattr(Path, "resolve", forbidden_resolve)
    with pytest.raises(HTTPException) as excinfo:
        audio_inputs.reference_audio_root()
    assert excinfo.value.status_code == 500


def test_configured_models_root_cannot_be_unc(monkeypatch):
    monkeypatch.setattr(api_module.config, "models_dir", r"\\server\share\models")

    def forbidden_resolve(self, *args, **kwargs):
        raise AssertionError("filesystem resolution must not run for a network path")

    monkeypatch.setattr(Path, "resolve", forbidden_resolve)
    with pytest.raises(ValueError):
        api_module.models_root()


def test_lifespan_uses_the_unified_models_root():
    source = (Path(__file__).resolve().parents[2] / "API" / "api.py").read_text(encoding="utf-8")
    assert "models_dir = models_root()" in source
    assert "models_dir = config.models_dir.resolve()" not in source
