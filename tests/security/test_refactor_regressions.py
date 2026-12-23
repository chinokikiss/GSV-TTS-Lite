"""Focused regressions for the API hardening refactor."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import httpx
import pytest

from API import secure_download as sd
from API.audio_inputs import AudioSession


@pytest.mark.parametrize(
    ("raw_url", "expected_host", "pinned_ip"),
    [
        ("http://audio.example/ref.wav", "audio.example", "93.184.216.34"),
        ("http://audio.example:443/ref.wav", "audio.example:443", "93.184.216.34"),
        ("https://audio.example:80/ref.wav", "audio.example:80", "93.184.216.34"),
        ("https://audio.example/ref.wav", "audio.example", "93.184.216.34"),
        (
            "http://[2001:4860:4860::8888]/ref.wav",
            "[2001:4860:4860::8888]",
            "2001:4860:4860::8888",
        ),
    ],
)
def test_host_header_preserves_original_authority(raw_url, expected_host, pinned_ip):
    url = httpx.URL(raw_url)
    fetcher = sd.SecureFetcher()
    request = fetcher._build_request(url, url.host, pinned_ip)

    assert request.headers["host"] == expected_host


def test_explicit_zero_port_is_not_replaced_with_the_scheme_default():
    url = httpx.URL("http://audio.example:0/ref.wav")
    fetcher = sd.SecureFetcher(policy=sd.RemoteAudioPolicy())

    assert sd._split_host_port(url) == ("audio.example", 0)
    with pytest.raises(sd.RemoteAccessDenied, match="port not allowed"):
        fetcher._validate_url(url)


def test_http_client_does_not_require_the_httpx_proxy_keyword(monkeypatch):
    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(sd.httpx, "AsyncClient", fake_client)
    fetcher = sd.SecureFetcher(transport=lambda _pinned: object())

    fetcher.client(httpx.URL("https://audio.example/ref.wav"))

    assert captured["trust_env"] is False
    assert "proxy" not in captured
    assert captured["transport"] is not None


def test_budget_release_skips_many_closed_event_loops_iteratively():
    budget = sd.DownloadBudget(1)
    stale_waiters = 1500
    budget.in_flight = 1

    class ClosedLoop:
        def is_closed(self):
            return True

    class StaleFuture:
        def cancelled(self):
            return False

    for _ in range(stale_waiters):
        budget._waiters.append((ClosedLoop(), StaleFuture()))

    budget.waiting = stale_waiters
    budget.release()

    assert budget.waiting == 0
    assert budget.in_flight == 0


def test_budget_release_without_an_owned_slot_is_rejected():
    budget = sd.DownloadBudget(1)

    with pytest.raises(RuntimeError, match="without an acquired slot"):
        budget.release()

    assert budget.in_flight == 0


def test_timeout_error_and_logs_do_not_expose_signed_query_parameters(caplog, tmp_path):
    token = "private-signed-token"

    async def slow_resolver(host: str, port: int) -> list[str]:
        await asyncio.sleep(0.05)
        return ["93.184.216.34"]

    fetcher = sd.SecureFetcher(
        policy=sd.RemoteAudioPolicy(total_timeout=0.005, queue_timeout=1.0),
        download_dir=tmp_path,
        resolver=slow_resolver,
    )

    with caplog.at_level(logging.WARNING):
        with pytest.raises(sd.RemoteFetchFailed) as excinfo:
            asyncio.run(
                fetcher.fetch(f"https://audio.example/ref.wav?signature={token}")
            )

    assert "total timeout" in str(excinfo.value)
    assert token not in str(excinfo.value)
    assert token not in caplog.text


def test_transport_error_does_not_log_signed_query_parameters(caplog, tmp_path):
    token = "private-signed-token"

    def transport(_pinned):
        async def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(f"connection failed: {token}", request=request)

        return httpx.MockTransport(handler)

    fetcher = sd.SecureFetcher(
        policy=sd.RemoteAudioPolicy(),
        download_dir=tmp_path,
        resolver=lambda host, port: asyncio.sleep(0, result=["93.184.216.34"]),
        transport=transport,
    )

    with caplog.at_level(logging.WARNING):
        with pytest.raises(sd.RemoteFetchFailed) as excinfo:
            asyncio.run(
                fetcher.fetch(f"https://audio.example/ref.wav?signature={token}")
            )

    assert "ConnectError" in str(excinfo.value)
    assert token not in str(excinfo.value)
    assert token not in caplog.text


def test_audio_session_owns_and_cleans_stream_resources(tmp_path):
    session = AudioSession(base=tmp_path)
    workdir = Path(session._workdir())

    async def source():
        yield b"first chunk"
        await asyncio.Event().wait()

    async def scenario():
        stream = session.manage_stream(source())
        assert await anext(stream) == b"first chunk"
        await stream.aclose()

    asyncio.run(scenario())

    assert not workdir.exists()
    session.cleanup()  # cleanup is idempotent


def test_audio_session_cleans_resources_after_normal_stream_completion(tmp_path):
    session = AudioSession(base=tmp_path)
    workdir = Path(session._workdir())

    async def source():
        yield 1
        yield 2

    async def scenario():
        return [item async for item in session.manage_stream(source())]

    assert asyncio.run(scenario()) == [1, 2]
    assert not workdir.exists()
