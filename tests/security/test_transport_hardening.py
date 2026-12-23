"""Transport-level hardening tests: ambient proxy, concurrency, real TLS, cancellation.

These complement test_secure_download.py, which mocks the network. Everything here uses
real loopback sockets and a throwaway local CA.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from API import secure_download as sd  # noqa: E402
from _netfixtures import TcpHttpServer, WAV_BODY, make_ca, temp_dir  # noqa: E402


def free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def resolver_for(mapping: dict[str, list[str]]):
    async def resolver(host: str, port: int) -> list[str]:
        return mapping[host]

    return resolver


# -- ambient proxy ---------------------------------------------------------------------


def test_ambient_proxy_cannot_influence_the_fetch(tmp_path, monkeypatch):
    """An env/registry proxy must never receive the request, even for a closed port."""
    closed = free_port()
    with TcpHttpServer() as ambient:
        monkeypatch.setenv("HTTP_PROXY", ambient.url)
        monkeypatch.setenv("http_proxy", ambient.url)
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        fetcher = sd.SecureFetcher(
            policy=sd.RemoteAudioPolicy(
                allow_private_network=True,
                allowed_ports=frozenset({closed}),
                connect_timeout=0.5,
                total_timeout=5.0,
            ),
            download_dir=tmp_path,
            resolver=resolver_for({"audio.example": ["127.0.0.1"]}),
        )
        with pytest.raises(sd.RemoteFetchFailed):
            asyncio.run(fetcher.fetch(f"http://audio.example:{closed}/ref.wav"))
    assert ambient.connects == 0, "the ambient proxy must not receive the request"


def test_successful_fetch_never_touches_an_ambient_proxy(tmp_path, monkeypatch):
    """Same check on the success path: the body must come from the pinned target."""
    with TcpHttpServer() as target, TcpHttpServer() as ambient:
        monkeypatch.setenv("HTTP_PROXY", ambient.url)
        monkeypatch.setenv("http_proxy", ambient.url)
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        fetcher = sd.SecureFetcher(
            policy=sd.RemoteAudioPolicy(
                allow_private_network=True,
                allowed_ports=frozenset({target.port}),
                total_timeout=5.0,
            ),
            download_dir=tmp_path,
            resolver=resolver_for({"audio.example": ["127.0.0.1"]}),
        )
        fetched = asyncio.run(fetcher.fetch(f"http://audio.example:{target.port}/ref.wav"))
    assert Path(fetched.path).read_bytes() == WAV_BODY
    assert target.connects == 1
    assert ambient.connects == 0


# -- concurrency -----------------------------------------------------------------------


def test_global_download_concurrency_limit(tmp_path):
    state = {"active": 0, "peak": 0}

    async def slow(request: httpx.Request) -> httpx.Response:
        state["active"] += 1
        state["peak"] = max(state["peak"], state["active"])
        await asyncio.sleep(0.05)
        state["active"] -= 1
        return httpx.Response(200, headers={"content-type": "audio/wav"}, content=WAV_BODY)

    def transport(_pinned: httpx.URL) -> httpx.AsyncBaseTransport:
        return httpx.MockTransport(slow)

    fetcher = sd.SecureFetcher(
        policy=sd.RemoteAudioPolicy(max_concurrency=2),
        download_dir=tmp_path,
        resolver=resolver_for({"audio.example": ["93.184.216.34"]}),
        transport=transport,
    )

    async def burst() -> None:
        await asyncio.gather(
            *(fetcher.fetch("http://audio.example/ref.wav") for _ in range(6))
        )

    asyncio.run(burst())
    assert state["peak"] <= 2, f"peak concurrency {state['peak']} exceeded the limit"


# -- real TLS --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pki():
    directory = temp_dir()
    ca = make_ca(directory)
    good_cert, good_key = ca.issue("audio.example", directory)
    wrong_cert, wrong_key = ca.issue("other.example", directory)
    return {
        "ca": ca,
        "good": (good_cert, good_key),
        "wrong": (wrong_cert, wrong_key),
        "dir": directory,
    }


def _tls_fetcher(tmp_path, port, ca_file, resolver_host="audio.example"):
    return sd.SecureFetcher(
        policy=sd.RemoteAudioPolicy(
            allowed_hosts=frozenset({resolver_host}),
            allowed_ports=frozenset({port}),
            tls_ca_file=str(ca_file) if ca_file else None,
            total_timeout=10.0,
        ),
        download_dir=tmp_path,
        resolver=resolver_for({resolver_host: ["127.0.0.1"]}),
    )


def test_tls_untrusted_certificate_is_rejected(tmp_path, pki):
    with TcpHttpServer(tls=pki["good"]) as server:
        fetcher = _tls_fetcher(tmp_path, server.port, ca_file=None)
        with pytest.raises(sd.RemoteFetchFailed) as excinfo:
            asyncio.run(fetcher.fetch(f"https://audio.example:{server.port}/ref.wav"))
    assert "transport failure" in str(excinfo.value)


def test_tls_trusted_ca_verifies_the_original_hostname(tmp_path, pki):
    """The connection goes to 127.0.0.1 but the certificate is issued to audio.example.

    Success proves SNI/hostname verification uses the original name, not the pinned IP.
    """
    with TcpHttpServer(tls=pki["good"]) as server:
        fetcher = _tls_fetcher(tmp_path, server.port, ca_file=pki["ca"].cert_path)
        fetched = asyncio.run(fetcher.fetch(f"https://audio.example:{server.port}/ref.wav"))
    assert Path(fetched.path).read_bytes() == WAV_BODY
    assert server.connects == 1


def test_tls_hostname_mismatch_is_rejected(tmp_path, pki):
    with TcpHttpServer(tls=pki["wrong"]) as server:
        fetcher = _tls_fetcher(tmp_path, server.port, ca_file=pki["ca"].cert_path)
        with pytest.raises(sd.RemoteFetchFailed):
            asyncio.run(fetcher.fetch(f"https://audio.example:{server.port}/ref.wav"))


# -- cancellation ----------------------------------------------------------------------


def test_cancellation_leaves_no_tempfile(tmp_path):
    async def hang(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, headers={"content-type": "audio/wav"}, content=WAV_BODY)

    fetcher = sd.SecureFetcher(
        policy=sd.RemoteAudioPolicy(total_timeout=30.0),
        download_dir=tmp_path,
        resolver=resolver_for({"audio.example": ["93.184.216.34"]}),
        transport=lambda _p: httpx.MockTransport(hang),
    )

    async def scenario() -> None:
        task = asyncio.create_task(fetcher.fetch("http://audio.example/ref.wav"))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert list(tmp_path.iterdir()) == []
