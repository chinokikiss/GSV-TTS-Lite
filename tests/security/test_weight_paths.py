"""Model-weight path confinement tests.

The public API lets callers pass ``gpt_model`` / ``sovits_model`` and exposes
``/set_gpt_weights`` / ``/set_sovits_weights``. Paths must stay inside the configured
``models_dir``; absolute paths, parent traversal and symlink escapes are rejected without
echoing the attempted path.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

import API.api as api


class DummyCache:
    def __init__(self):
        self.models: dict[str, object] = {}

    def prepare(self, path):
        return None


class DummyTTS:
    _infer_lock = threading.Lock()

    def __init__(self, calls):
        self.calls = calls

    def load_gpt_model(self, path):
        self.calls.append(("gpt", path))

    def load_sovits_model(self, path):
        self.calls.append(("sovits", path))


class FailingTTS:
    _infer_lock = threading.Lock()

    def load_gpt_model(self, path):
        raise RuntimeError(f"cannot parse checkpoint at {path}")

    def load_sovits_model(self, path):
        raise RuntimeError(f"cannot parse checkpoint at {path}")


@pytest.fixture()
def models_dir(tmp_path, monkeypatch):
    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.setattr(api.config, "models_dir", root)
    return root


def make_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not-a-real-checkpoint")
    return path


def test_relative_and_absolute_paths_inside_models_dir_are_allowed(models_dir):
    relative = make_file(models_dir / "voice" / "gpt.ckpt")
    assert api.weight_path("voice/gpt.ckpt") == str(relative.resolve())
    assert api.weight_path(str(relative)) == str(relative.resolve())


def test_project_root_relative_spelling_still_works(tmp_path, monkeypatch):
    project = tmp_path / "project"
    root = project / "models"
    root.mkdir(parents=True)
    weight = make_file(root / "voice" / "gpt.ckpt")
    monkeypatch.setattr(api, "project_root", project)
    monkeypatch.setattr(api.config, "models_dir", root)
    assert api.weight_path("models/voice/gpt.ckpt") == str(weight.resolve())


def test_absolute_path_outside_models_dir_is_rejected(models_dir, tmp_path):
    outside = make_file(tmp_path / "outside.ckpt")
    with pytest.raises(ValueError) as excinfo:
        api.weight_path(str(outside))
    assert str(outside) not in str(excinfo.value)
    assert "models directory" in str(excinfo.value).lower()


def test_parent_traversal_is_rejected(models_dir, tmp_path):
    make_file(tmp_path / "outside.ckpt")
    with pytest.raises(ValueError) as excinfo:
        api.weight_path("../outside.ckpt")
    assert str(tmp_path) not in str(excinfo.value)


def test_symlink_inside_models_dir_cannot_escape(models_dir, tmp_path):
    outside = make_file(tmp_path / "outside.ckpt")
    link = models_dir / "linked.ckpt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")
    with pytest.raises(ValueError):
        api.weight_path("linked.ckpt")


def test_select_models_rejects_paths_outside_models_dir(models_dir, tmp_path):
    outside = make_file(tmp_path / "outside.ckpt")
    request = SimpleNamespace(gpt_model=str(outside), sovits_model=None)
    with pytest.raises(HTTPException) as excinfo:
        api.select_models(request)
    assert excinfo.value.status_code == 400
    assert str(outside) not in str(excinfo.value.detail)


@pytest.mark.parametrize(
    "route,key",
    [
        ("/set_gpt_weights", "gpt_model"),
        ("/set_sovits_weights", "sovits_model"),
    ],
)
def test_set_weight_endpoints_reject_outside_paths(models_dir, tmp_path, monkeypatch, route, key):
    monkeypatch.setenv("GSV_ALLOW_MODEL_SWITCHING", "1")
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(api, "tts", DummyTTS(calls))
    monkeypatch.setattr(api, "gpt_cache", DummyCache())
    monkeypatch.setattr(api, "sovits_cache", DummyCache())
    monkeypatch.setattr(api, "default_models", {})
    outside = make_file(tmp_path / "outside.ckpt")

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://testserver"
        ) as client:
            return await client.get(route, params={"weights_path": str(outside)})

    response = asyncio.run(run())
    assert response.status_code == 400
    assert str(outside) not in response.text
    assert calls == []
    assert api.default_models == {}


@pytest.mark.parametrize("route,key", [("/set_gpt_weights", "gpt_model"), ("/set_sovits_weights", "sovits_model")])
def test_set_weight_endpoints_accept_paths_inside_models_dir(models_dir, monkeypatch, route, key):
    monkeypatch.setenv("GSV_ALLOW_MODEL_SWITCHING", "1")
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(api, "tts", DummyTTS(calls))
    monkeypatch.setattr(api, "gpt_cache", DummyCache())
    monkeypatch.setattr(api, "sovits_cache", DummyCache())
    monkeypatch.setattr(api, "default_models", {})
    inside = make_file(models_dir / "voice.ckpt")

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://testserver"
        ) as client:
            return await client.get(route, params={"weights_path": "voice.ckpt"})

    response = asyncio.run(run())
    assert response.status_code == 200, response.text
    assert api.default_models[key] == str(inside.resolve())
    assert calls and calls[0][1] == str(inside.resolve())


@pytest.mark.parametrize("route", ["/set_gpt_weights", "/set_sovits_weights"])
def test_loader_errors_do_not_leak_model_paths(models_dir, monkeypatch, route):
    monkeypatch.setenv("GSV_ALLOW_MODEL_SWITCHING", "1")
    monkeypatch.setattr(api, "tts", FailingTTS())
    monkeypatch.setattr(api, "gpt_cache", DummyCache())
    monkeypatch.setattr(api, "sovits_cache", DummyCache())
    monkeypatch.setattr(api, "default_models", {})
    inside = make_file(models_dir / "voice.ckpt")

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://testserver"
        ) as client:
            return await client.get(route, params={"weights_path": "voice.ckpt"})

    response = asyncio.run(run())
    assert response.status_code == 400
    assert "Model could not be loaded" in response.text
    assert str(inside) not in response.text
    assert "cannot parse checkpoint" not in response.text


@pytest.mark.parametrize("route", ["/set_gpt_weights", "/set_sovits_weights"])
def test_model_switching_is_disabled_by_default(models_dir, monkeypatch, route):
    monkeypatch.delenv("GSV_ALLOW_MODEL_SWITCHING", raising=False)
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(api, "tts", DummyTTS(calls))
    monkeypatch.setattr(api, "gpt_cache", DummyCache())
    monkeypatch.setattr(api, "sovits_cache", DummyCache())
    monkeypatch.setattr(api, "default_models", {})
    make_file(models_dir / "voice.ckpt")

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://testserver"
        ) as client:
            return await client.get(route, params={"weights_path": "voice.ckpt"})

    response = asyncio.run(run())
    assert response.status_code == 403
    assert "disabled" in response.text.lower()
    assert calls == []
    assert api.default_models == {}
