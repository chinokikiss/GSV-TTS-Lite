"""API-level integration tests.

They import the real ``API/api.py`` application (heavy model imports are lazy, so this
works without torch or weights), replace only the inference layer, and exercise the
actual routes: the opt-in gate, the hardened fetch path, and temp-file cleanup for
non-streaming and streaming responses.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from API import secure_download as sd  # noqa: E402
from _netfixtures import TcpHttpServer, WAV_BODY  # noqa: E402


class Clip:
    audio_len_s = 0.5
    samplerate = 16000
    audio_data = np.zeros(1600, dtype=np.float32)
    subtitles = ""
    orig_text = "hello"

    def save(self, path: str) -> None:
        Path(path).write_bytes(b"RIFF")


class StubTTS:
    def infer(self):  # pragma: no cover - never called, patched out
        raise AssertionError("inference should be patched")

    def infer_batched(self):  # pragma: no cover
        raise AssertionError("inference should be patched")

    def infer_stream(self):  # pragma: no cover
        raise AssertionError("inference should be patched")


@pytest.fixture()
def api_module(monkeypatch):
    api = importlib.import_module("API.api")
    calls: list[tuple] = []

    async def fake_infer(method, voice, **args):
        calls.append(("infer", voice, args))
        if getattr(method, "__name__", "") == "infer_batched":
            return [Clip(), Clip()]
        return Clip()

    async def fake_stream_clips(voice, **args):
        calls.append(("stream", voice, args))
        if args.get("media_type") is not None:
            # the v2 streaming branch yields already-encoded bytes
            yield b"RIFFpart"
            return
        yield Clip()
        yield Clip()

    monkeypatch.setattr(api, "tts", StubTTS())
    monkeypatch.setattr(api, "infer", fake_infer)
    monkeypatch.setattr(api, "stream_clips", fake_stream_clips)
    monkeypatch.setattr(api, "save_clip", lambda clip: "stub.wav")
    monkeypatch.setattr(api, "pack_audio", lambda *a, **k: b"RIFFstub")
    api.calls = calls  # type: ignore[attr-defined]
    return api


@pytest.fixture()
def audio_inputs_module():
    return importlib.import_module("API.audio_inputs")


def client_for(api):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://testserver"
    )


def local_wav(tmp_path: Path) -> str:
    path = tmp_path / "local.wav"
    path.write_bytes(WAV_BODY)
    return str(path)


def allow_local_reference_root(monkeypatch, root: Path) -> None:
    monkeypatch.setenv("GSV_REFERENCE_AUDIO_ROOT", str(root))


def enable_remote(monkeypatch, audio_inputs, port: int, capture: list[str] | None = None):
    monkeypatch.setenv("GSV_ALLOW_REMOTE_AUDIO", "1")
    monkeypatch.setattr(
        audio_inputs,
        "remote_audio_policy",
        lambda: sd.RemoteAudioPolicy(
            allow_private_network=True, allowed_ports=frozenset({port})
        ),
    )
    if capture is not None:
        original = audio_inputs.secure_download.fetch_audio

        async def spy(url, **kwargs):
            capture.append(kwargs["download_dir"])
            return await original(url, **kwargs)

        monkeypatch.setattr(audio_inputs.secure_download, "fetch_audio", spy)


def remote_payloads(remote_url: str, local: str) -> list[tuple[str, dict]]:
    return [
        (
            "/tts/single",
            {
                "text": "hello",
                "speaker_audio": remote_url,
                "prompt_audio": local,
                "prompt_text": "hi",
            },
        ),
        (
            "/tts/batched",
            {
                "texts": ["hello"],
                "speaker_audio": remote_url,
                "prompt_audio": local,
                "prompt_text": "hi",
            },
        ),
        (
            "/tts/stream",
            {
                "text": "hello",
                "speaker_audio": remote_url,
                "prompt_audio": local,
                "prompt_text": "hi",
            },
        ),
        (
            "/tts",
            {"text": "hello", "ref_audio_path": remote_url, "prompt_text": "hi"},
        ),
    ]


@pytest.mark.parametrize("path,payload", [("single", 0), ("batched", 1), ("stream", 2), ("v2", 3)])
def test_remote_urls_are_disabled_by_default_without_any_connection(
    api_module, monkeypatch, tmp_path, path, payload
):
    monkeypatch.delenv("GSV_ALLOW_REMOTE_AUDIO", raising=False)
    with TcpHttpServer() as probe:
        remote = probe.url + "/ref.wav"
        payloads = remote_payloads(remote, local_wav(tmp_path))
        route, body = payloads[payload]

        async def run():
            async with client_for(api_module) as client:
                return await client.post(route, json=body)

        response = asyncio.run(run())
    assert response.status_code == 400
    assert "disabled" in response.text.lower()
    assert probe.connects == 0, "a disabled remote URL must not open a socket"


def test_enabled_remote_fetch_works_and_temp_dir_is_removed(
    api_module, audio_inputs_module, monkeypatch, tmp_path
):
    allow_local_reference_root(monkeypatch, tmp_path)
    captured: list[str] = []
    with TcpHttpServer() as probe:
        enable_remote(monkeypatch, audio_inputs_module, probe.port, captured)
        payload = {
            "text": "hello",
            "speaker_audio": probe.url + "/ref.wav",
            "prompt_audio": local_wav(tmp_path),
            "prompt_text": "hi",
        }

        async def run():
            async with client_for(api_module) as client:
                return await client.post("/tts/single", json=payload)

        response = asyncio.run(run())
        assert response.status_code == 200, response.text
        assert probe.connects == 1
    assert captured and not Path(captured[0]).exists(), "download temp dir must be cleaned"


def test_enabled_but_denied_url_returns_public_detail_and_no_internal_text(
    api_module, audio_inputs_module, monkeypatch, tmp_path
):
    monkeypatch.setenv("GSV_ALLOW_REMOTE_AUDIO", "1")
    monkeypatch.setattr(
        audio_inputs_module, "remote_audio_policy", lambda: sd.RemoteAudioPolicy()
    )
    with TcpHttpServer() as probe:
        payload = {
            "text": "hello",
            "speaker_audio": probe.url + "/ref.wav",
            "prompt_audio": local_wav(tmp_path),
            "prompt_text": "hi",
        }

        async def run():
            async with client_for(api_module) as client:
                return await client.post("/tts/single", json=payload)

        response = asyncio.run(run())
    assert response.status_code == 502
    assert "(ref:" in response.text
    for leak in ("127.0.0.1", "audio.example", str(probe.port), "http://"):
        assert leak not in response.text, f"{leak} leaked in {response.text}"
    assert probe.connects == 0


def test_v2_endpoint_fetches_remote_and_aux_and_cleans_up(
    api_module, audio_inputs_module, monkeypatch, tmp_path
):
    captured: list[str] = []
    with TcpHttpServer() as probe:
        enable_remote(monkeypatch, audio_inputs_module, probe.port, captured)
        payload = {
            "text": "hello",
            "ref_audio_path": probe.url + "/ref.wav",
            "aux_ref_audio_paths": [probe.url + "/aux.wav"],
            "prompt_text": "hi",
            "media_type": "wav",
        }

        async def run():
            async with client_for(api_module) as client:
                return await client.post("/tts", json=payload)

        response = asyncio.run(run())
        assert response.status_code == 200, response.text
        assert response.content == b"RIFFstub"
        assert probe.connects == 2
    assert captured and all(not Path(d).exists() for d in captured)


def test_stream_endpoint_cleans_up_after_response_finishes(
    api_module, audio_inputs_module, monkeypatch, tmp_path
):
    allow_local_reference_root(monkeypatch, tmp_path)
    captured: list[str] = []
    with TcpHttpServer() as probe:
        enable_remote(monkeypatch, audio_inputs_module, probe.port, captured)
        payload = {
            "text": "hello",
            "speaker_audio": probe.url + "/ref.wav",
            "prompt_audio": local_wav(tmp_path),
            "prompt_text": "hi",
        }

        async def run():
            async with client_for(api_module) as client:
                async with client.stream("POST", "/tts/stream", json=payload) as response:
                    assert response.status_code == 200
                    text = "".join([chunk async for chunk in response.aiter_text()])
            return text

        text = asyncio.run(run())
        assert "event: done" in text
        assert probe.connects == 1
    assert captured and not Path(captured[0]).exists()


def test_v2_streaming_branch_cleans_up(api_module, audio_inputs_module, monkeypatch, tmp_path):
    captured: list[str] = []
    with TcpHttpServer() as probe:
        enable_remote(monkeypatch, audio_inputs_module, probe.port, captured)
        payload = {
            "text": "hello",
            "ref_audio_path": probe.url + "/ref.wav",
            "prompt_text": "hi",
            "media_type": "wav",
            "streaming_mode": 1,
        }

        async def run():
            async with client_for(api_module) as client:
                async with client.stream("POST", "/tts", json=payload) as response:
                    assert response.status_code == 200
                    return "".join([chunk async for chunk in response.aiter_text()])

        asyncio.run(run())
        assert probe.connects == 1
    assert captured and not Path(captured[0]).exists()


def test_api_uses_examples_as_the_default_reference_root(api_module, monkeypatch):
    monkeypatch.delenv("GSV_ALLOW_REMOTE_AUDIO", raising=False)
    monkeypatch.delenv("GSV_REFERENCE_AUDIO_ROOT", raising=False)
    payload = {
        "text": "hello",
        "speaker_audio": "AnAn.ogg",
        "prompt_audio": "AnAn.ogg",
        "prompt_text": "hi",
    }

    async def run():
        async with client_for(api_module) as client:
            return await client.post("/tts/single", json=payload)

    response = asyncio.run(run())
    assert response.status_code == 200, response.text


def test_local_files_still_work_without_the_env_switch(api_module, monkeypatch, tmp_path):
    monkeypatch.delenv("GSV_ALLOW_REMOTE_AUDIO", raising=False)
    allow_local_reference_root(monkeypatch, tmp_path)
    payload = {
        "text": "hello",
        "speaker_audio": local_wav(tmp_path),
        "prompt_audio": local_wav(tmp_path),
        "prompt_text": "hi",
    }

    async def run():
        async with client_for(api_module) as client:
            return await client.post("/tts/single", json=payload)

    response = asyncio.run(run())
    assert response.status_code == 200, response.text


def test_api_rejects_absolute_reference_path_outside_configured_root(
    api_module, monkeypatch, tmp_path
):
    root = tmp_path / "allowed"
    root.mkdir()
    inside = root / "voice.wav"
    inside.write_bytes(WAV_BODY)
    outside = tmp_path / "private-secret.wav"
    outside.write_bytes(WAV_BODY)
    allow_local_reference_root(monkeypatch, root)

    payload = {
        "text": "hello",
        "speaker_audio": str(outside),
        "prompt_audio": str(inside),
        "prompt_text": "hi",
    }

    async def run():
        async with client_for(api_module) as client:
            return await client.post("/tts/single", json=payload)

    response = asyncio.run(run())
    assert response.status_code == 400
    assert str(outside) not in response.text
    assert "reference audio root" in response.text.lower()


def test_api_source_routes_every_audio_input_through_session():
    """Structural guard: no handler may go back to the raw local-only helper."""
    api_source = (ROOT / "API" / "api.py").read_text(encoding="utf-8")
    inputs_source = (ROOT / "API" / "audio_inputs.py").read_text(encoding="utf-8")
    assert "local_audio(" not in api_source
    assert api_source.count("AudioSession()") >= 4
    assert "await session.resolve(request.speaker_audio)" in api_source
    assert "await session.resolve(request.prompt_audio)" in api_source
    assert "await session.resolve(request.ref_audio_path)" in api_source
    assert "await session.resolve(path)" in api_source
    assert "secure_download.fetch_audio" in inputs_source
    assert "GSV_ALLOW_REMOTE_AUDIO" in inputs_source


@pytest.mark.parametrize(
    "exc",
    [
        sd.RemoteAccessDenied("private address rejected for audio.example 127.0.0.1"),
        sd.RemoteFetchFailed("connection refused for audio.example 127.0.0.1:8080"),
    ],
)
def test_policy_and_transport_failures_have_one_public_shape(audio_inputs_module, exc):
    async def failing_fetch(*args, **kwargs):
        raise exc

    session = audio_inputs_module.AudioSession(enabled=True, fetch=failing_fetch)

    async def run():
        with pytest.raises(HTTPException) as excinfo:
            await session.resolve("http://audio.example/ref.wav")
        return excinfo.value

    http_error = asyncio.run(run())
    assert http_error.status_code == 502
    detail = str(http_error.detail)
    assert detail.startswith("remote audio unavailable (ref: ")
    for leak in ("audio.example", "127.0.0.1", "private address", "connection refused"):
        assert leak not in detail


def test_stream_error_event_hides_internal_exception(api_module, monkeypatch, tmp_path):
    allow_local_reference_root(monkeypatch, tmp_path)
    secret = r"C:\secret\internal-model.ckpt"

    async def failing_stream_clips(voice, **args):
        raise RuntimeError(f"cannot open {secret}")
        yield  # pragma: no cover

    monkeypatch.setattr(api_module, "stream_clips", failing_stream_clips)
    payload = {
        "text": "hello",
        "speaker_audio": local_wav(tmp_path),
        "prompt_audio": local_wav(tmp_path),
        "prompt_text": "hi",
    }

    async def run():
        async with client_for(api_module) as client:
            async with client.stream("POST", "/tts/stream", json=payload) as response:
                assert response.status_code == 200
                return "".join([chunk async for chunk in response.aiter_text()])

    text = asyncio.run(run())
    assert "event: error" in text
    assert "audio generation failed" in text
    assert "cannot open" not in text
    assert secret not in text
    assert "internal-model.ckpt" not in text

def test_audio_route_rejects_windows_backslash_traversal_and_non_generated_names(
    api_module, monkeypatch, tmp_path
):
    from urllib.parse import quote

    output = tmp_path / "output"
    output.mkdir()
    monkeypatch.setattr(api_module, "output_dir", output)

    valid_name = "tts_" + "a" * 32 + ".wav"
    (output / valid_name).write_bytes(b"RIFF-safe-audio")
    outside = tmp_path / "outside_output_secret.txt"
    outside.write_text("OUTSIDE_OUTPUT_SECRET_MARKER", encoding="utf-8")

    traversal = quote("..\\outside_output_secret.txt", safe="")

    async def run():
        async with client_for(api_module) as client:
            valid = await client.get(f"/audio/{valid_name}")
            escaped = await client.get(f"/audio/{traversal}")
            arbitrary = await client.get("/audio/outside_output_secret.txt")
            return valid, escaped, arbitrary

    valid, escaped, arbitrary = asyncio.run(run())
    assert valid.status_code == 200
    assert valid.content == b"RIFF-safe-audio"
    assert escaped.status_code == 404
    assert arbitrary.status_code == 404
    assert "OUTSIDE_OUTPUT_SECRET_MARKER" not in escaped.text
    assert "OUTSIDE_OUTPUT_SECRET_MARKER" not in arbitrary.text


def test_audio_route_rejects_uuid_named_symlink_outside_output(
    api_module, monkeypatch, tmp_path
):
    output = tmp_path / "output"
    output.mkdir()
    monkeypatch.setattr(api_module, "output_dir", output)

    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"OUTSIDE-SYMLINK-SECRET")
    link_name = "tts_" + "b" * 32 + ".wav"
    link = output / link_name
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")

    async def run():
        async with client_for(api_module) as client:
            return await client.get(f"/audio/{link_name}")

    response = asyncio.run(run())
    assert response.status_code == 404
    assert b"OUTSIDE-SYMLINK-SECRET" not in response.content
