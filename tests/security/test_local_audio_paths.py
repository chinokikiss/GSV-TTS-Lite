"""Regression tests for the local reference-audio filesystem boundary."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import HTTPException

from API.audio_inputs import (
    REFERENCE_AUDIO_ROOT_ENV,
    local_audio,
    reference_audio_root,
)


def test_default_reference_root_is_examples_directory(monkeypatch):
    monkeypatch.delenv(REFERENCE_AUDIO_ROOT_ENV, raising=False)

    expected = Path(__file__).resolve().parents[2] / "examples"
    assert reference_audio_root() == expected.resolve()
    assert local_audio("AnAn.ogg") == str((expected / "AnAn.ogg").resolve())


def test_relative_and_absolute_files_inside_root_are_allowed(tmp_path, monkeypatch):
    root = tmp_path / "references"
    nested = root / "nested"
    nested.mkdir(parents=True)
    audio = nested / "voice.wav"
    audio.write_bytes(b"RIFF")
    monkeypatch.delenv(REFERENCE_AUDIO_ROOT_ENV, raising=False)

    assert local_audio("nested/voice.wav", root) == str(audio.resolve())
    assert local_audio(str(audio), root) == str(audio.resolve())


def test_absolute_path_outside_root_is_rejected_without_echoing_path(tmp_path, monkeypatch):
    root = tmp_path / "references"
    root.mkdir()
    outside = tmp_path / "private" / "secret.wav"
    outside.parent.mkdir()
    outside.write_bytes(b"not really audio")
    monkeypatch.delenv(REFERENCE_AUDIO_ROOT_ENV, raising=False)

    with pytest.raises(HTTPException) as excinfo:
        local_audio(str(outside), root)

    assert excinfo.value.status_code == 400
    assert str(outside) not in str(excinfo.value.detail)
    assert "reference audio root" in str(excinfo.value.detail).lower()


def test_parent_traversal_is_rejected(tmp_path, monkeypatch):
    root = tmp_path / "references"
    root.mkdir()
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"secret")
    monkeypatch.delenv(REFERENCE_AUDIO_ROOT_ENV, raising=False)

    with pytest.raises(HTTPException) as excinfo:
        local_audio("../outside.wav", root)

    assert excinfo.value.status_code == 400
    assert str(outside) not in str(excinfo.value.detail)


def test_symlink_inside_root_cannot_escape_to_outside_file(tmp_path, monkeypatch):
    root = tmp_path / "references"
    root.mkdir()
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"secret")
    link = root / "linked.wav"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")
    monkeypatch.delenv(REFERENCE_AUDIO_ROOT_ENV, raising=False)

    with pytest.raises(HTTPException) as excinfo:
        local_audio("linked.wav", root)

    assert excinfo.value.status_code == 400
    assert str(outside) not in str(excinfo.value.detail)


def test_missing_and_outside_paths_have_the_same_public_error(tmp_path, monkeypatch):
    root = tmp_path / "references"
    root.mkdir()
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"secret")
    monkeypatch.delenv(REFERENCE_AUDIO_ROOT_ENV, raising=False)

    errors = []
    for value in (str(outside), "does-not-exist.wav"):
        with pytest.raises(HTTPException) as excinfo:
            local_audio(value, root)
        errors.append((excinfo.value.status_code, excinfo.value.detail))

    assert errors[0] == errors[1]


def test_environment_root_overrides_project_base(tmp_path, monkeypatch):
    configured = tmp_path / "allowed"
    configured.mkdir()
    audio = configured / "voice.wav"
    audio.write_bytes(b"RIFF")
    other_base = tmp_path / "project"
    other_base.mkdir()
    monkeypatch.setenv(REFERENCE_AUDIO_ROOT_ENV, str(configured))

    assert local_audio("voice.wav", other_base) == str(audio.resolve())


def test_non_directory_reference_root_is_a_server_configuration_error(tmp_path, monkeypatch):
    not_a_directory = tmp_path / "file"
    not_a_directory.write_text("x", encoding="utf-8")
    monkeypatch.setenv(REFERENCE_AUDIO_ROOT_ENV, str(not_a_directory))

    with pytest.raises(HTTPException) as excinfo:
        local_audio("voice.wav", tmp_path)

    assert excinfo.value.status_code == 500
