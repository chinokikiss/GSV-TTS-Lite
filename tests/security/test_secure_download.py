"""Security regression tests for API/secure_download.py.

The network is fully injected: every test declares the addresses a hostname resolves to and
the bytes an upstream would return. "Blocked" is therefore asserted on the *connection*
(the transport was never asked to open one), not on an HTTP status code.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from API import secure_download as sd  # noqa: E402

PUBLIC = "93.184.216.34"


class FakeNet:
    """Records pinned transports and answers from a routing table."""

    def __init__(self, routes: dict[str, httpx.Response | Exception]) -> None:
        self.routes = routes
        self.connections: list[str] = []
        self.requests: list[httpx.Request] = []

    def factory(self, pinned: httpx.URL) -> httpx.AsyncBaseTransport:
        self.connections.append(str(pinned))

        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            key = f"{request.headers.get('host')}{request.url.path}"
            entry = self.routes.get(key) or self.routes["default"]
            if isinstance(entry, Exception):
                raise entry
            return entry

        return httpx.MockTransport(handler)


def make_resolver(mapping: dict[str, list[str]]):
    calls: list[tuple[str, int]] = []

    async def resolver(host: str, port: int) -> list[str]:
        calls.append((host, port))
        if host not in mapping:
            raise OSError(f"no mapping for {host}")
        return mapping[host]

    return resolver, calls


def audio_response(body: bytes = b"RIFFdata", content_type: str = "audio/wav") -> httpx.Response:
    return httpx.Response(200, headers={"content-type": content_type}, content=body)


def run(coro):
    return asyncio.run(coro)


def fetcher(tmp_path, net, resolver, **policy_kwargs):
    return sd.SecureFetcher(
        policy=sd.RemoteAudioPolicy(**policy_kwargs),
        download_dir=tmp_path,
        resolver=resolver,
        transport=net.factory,
    )


# -- destination policy ---------------------------------------------------------------


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "127.10.10.10",
        "10.0.0.5",
        "192.168.1.1",
        "172.16.0.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "224.0.0.1",
        "255.255.255.255",
        "::1",
        "fe80::1",
        "fd00::1",
        "::ffff:127.0.0.1",
        "64:ff9b::7f00:1",
    ],
)
def test_non_public_addresses_are_refused(tmp_path, address):
    net = FakeNet({"default": audio_response()})
    resolver, _ = make_resolver({"audio.example": [address]})
    with pytest.raises(sd.RemoteAccessDenied):
        run(fetcher(tmp_path, net, resolver).fetch("http://audio.example/x.wav"))
    assert net.connections == [], "a connection must not be attempted for a refused address"


def test_mixed_answer_refused(tmp_path):
    net = FakeNet({"default": audio_response()})
    resolver, _ = make_resolver({"audio.example": [PUBLIC, "127.0.0.1"]})
    with pytest.raises(sd.RemoteAccessDenied):
        run(fetcher(tmp_path, net, resolver).fetch("http://audio.example/x.wav"))
    assert net.connections == []


@pytest.mark.parametrize("url", ["file:///etc/passwd", "gopher://127.0.0.1:6379/_x", "ftp://audio.example/a.wav"])
def test_non_http_schemes_refused(tmp_path, url):
    net = FakeNet({"default": audio_response()})
    resolver, _ = make_resolver({"audio.example": [PUBLIC]})
    with pytest.raises(sd.RemoteAccessDenied):
        run(fetcher(tmp_path, net, resolver).fetch(url))
    assert net.connections == []


def test_disallowed_port_refused(tmp_path):
    net = FakeNet({"default": audio_response()})
    resolver, calls = make_resolver({"audio.example": [PUBLIC]})
    with pytest.raises(sd.RemoteAccessDenied):
        run(fetcher(tmp_path, net, resolver).fetch("http://audio.example:8080/x.wav"))
    assert net.connections == [] and calls == []


def test_userinfo_refused(tmp_path):
    net = FakeNet({"default": audio_response()})
    resolver, _ = make_resolver({"audio.example": [PUBLIC]})
    with pytest.raises(sd.RemoteAccessDenied):
        run(fetcher(tmp_path, net, resolver).fetch("http://user:pass@audio.example/x.wav"))
    assert net.connections == []


def test_trusted_host_may_use_private_network(tmp_path):
    net = FakeNet({"default": audio_response()})
    resolver, _ = make_resolver({"tts-cache.internal": ["10.0.0.7"]})
    fetched = run(
        fetcher(tmp_path, net, resolver, allowed_hosts=frozenset({"tts-cache.internal"})).fetch(
            "http://tts-cache.internal/ref.wav"
        )
    )
    assert Path(fetched.path).read_bytes() == b"RIFFdata"
    assert "10.0.0.7" in net.connections[0]


# -- connection pinning ---------------------------------------------------------------


def test_connection_is_pinned_to_validated_address(tmp_path):
    net = FakeNet({"audio.example/ref.wav": audio_response()})
    resolver, calls = make_resolver({"audio.example": [PUBLIC]})
    fetched = run(fetcher(tmp_path, net, resolver).fetch("https://audio.example/ref.wav"))

    assert len(calls) == 1
    assert net.connections and PUBLIC in net.connections[0]
    sent = net.requests[0]
    assert sent.url.host == PUBLIC, "the client must connect to the validated IP"
    assert sent.headers["host"] == "audio.example", "SNI/Host must keep the original name"
    assert sent.extensions["sni_hostname"] == "audio.example"
    assert fetched.bytes_written == 8
    assert Path(fetched.path).read_bytes() == b"RIFFdata"


def test_dns_rebinding_cannot_redirect_the_connection(tmp_path):
    """Second resolution returns loopback; the fetch must still use the first address."""
    answers = [[PUBLIC], ["127.0.0.1"]]
    calls: list[str] = []

    async def resolver(host: str, port: int) -> list[str]:
        calls.append(host)
        return answers[min(len(calls) - 1, 1)]

    net = FakeNet({"default": audio_response()})
    fetched = run(fetcher(tmp_path, net, resolver).fetch("http://audio.example/ref.wav"))

    assert calls == ["audio.example"], "exactly one resolution per hop"
    assert net.connections and net.connections[0].startswith(f"http://{PUBLIC}")
    assert fetched.bytes_written == 8


# -- redirect policy ------------------------------------------------------------------


def test_redirect_to_private_address_is_refused(tmp_path):
    net = FakeNet(
        {
            "audio.example/start": httpx.Response(
                302, headers={"location": "http://169.254.169.254/latest/meta-data/"}
            ),
            "default": audio_response(),
        }
    )
    resolver, _ = make_resolver(
        {"audio.example": [PUBLIC], "169.254.169.254": ["169.254.169.254"]}
    )
    with pytest.raises(sd.RemoteAccessDenied):
        run(fetcher(tmp_path, net, resolver).fetch("http://audio.example/start"))
    assert len(net.connections) == 1, "the second hop must never open a connection"
    assert all("169.254" not in c for c in net.connections)


def test_redirect_chain_is_bounded(tmp_path):
    def hop(request):
        return httpx.Response(302, headers={"location": "/again"})

    net = FakeNet({"default": httpx.Response(302, headers={"location": "/again"})})
    resolver, _ = make_resolver({"audio.example": [PUBLIC]})
    with pytest.raises((sd.RemoteAccessDenied, sd.RemoteFetchFailed)):
        run(fetcher(tmp_path, net, resolver, max_redirects=2).fetch("http://audio.example/a"))
    assert len(net.connections) == 3


def test_https_to_http_downgrade_refused(tmp_path):
    net = FakeNet(
        {
            "audio.example/start": httpx.Response(
                302, headers={"location": "http://audio.example/plain.wav"}
            ),
            "default": audio_response(),
        }
    )
    resolver, _ = make_resolver({"audio.example": [PUBLIC]})
    with pytest.raises(sd.RemoteAccessDenied):
        run(fetcher(tmp_path, net, resolver).fetch("https://audio.example/start"))
    assert len(net.connections) == 1


def test_allowed_redirect_hop_completes(tmp_path):
    net = FakeNet(
        {
            "audio.example/start": httpx.Response(
                302, headers={"location": "https://cdn.example/ref.wav"}
            ),
            "cdn.example/ref.wav": audio_response(),
            "default": audio_response(),
        }
    )
    resolver, calls = make_resolver({"audio.example": [PUBLIC], "cdn.example": ["93.184.216.35"]})
    fetched = run(fetcher(tmp_path, net, resolver).fetch("https://audio.example/start"))
    assert fetched.hops == ["https://audio.example/start", "https://cdn.example/ref.wav"]
    assert [c[0] for c in calls] == ["audio.example", "cdn.example"]


# -- resource limits ------------------------------------------------------------------


def test_oversized_body_aborted_and_tempfile_removed(tmp_path):
    net = FakeNet({"default": audio_response(b"\x00" * (2 * 1024 * 1024))})
    resolver, _ = make_resolver({"audio.example": [PUBLIC]})
    with pytest.raises(sd.RemoteFetchFailed):
        run(fetcher(tmp_path, net, resolver, max_bytes=64 * 1024).fetch("http://audio.example/x.wav"))
    assert list(tmp_path.iterdir()) == []


def test_content_type_refused(tmp_path):
    net = FakeNet({"default": audio_response(b"<html>", "text/html")})
    resolver, _ = make_resolver({"audio.example": [PUBLIC]})
    with pytest.raises(sd.RemoteAccessDenied):
        run(fetcher(tmp_path, net, resolver).fetch("http://audio.example/ref.wav"))
    assert list(tmp_path.iterdir()) == []


def test_disallowed_suffix_refused(tmp_path):
    net = FakeNet({"default": audio_response()})
    resolver, _ = make_resolver({"audio.example": [PUBLIC]})
    with pytest.raises(sd.RemoteAccessDenied):
        run(fetcher(tmp_path, net, resolver).fetch("http://audio.example/ref.sh"))
    assert list(tmp_path.iterdir()) == []


def test_upstream_error_status_wrapped(tmp_path):
    net = FakeNet({"default": httpx.Response(500, content=b"boom")})
    resolver, _ = make_resolver({"audio.example": [PUBLIC]})
    with pytest.raises(sd.RemoteFetchFailed):
        run(fetcher(tmp_path, net, resolver).fetch("http://audio.example/ref.wav"))
    assert list(tmp_path.iterdir()) == []


def test_empty_body_rejected(tmp_path):
    net = FakeNet({"default": audio_response(b"")})
    resolver, _ = make_resolver({"audio.example": [PUBLIC]})
    with pytest.raises(sd.RemoteFetchFailed):
        run(fetcher(tmp_path, net, resolver).fetch("http://audio.example/ref.wav"))
    assert list(tmp_path.iterdir()) == []


def test_total_timeout_enforced(tmp_path):
    async def slow(request):
        await asyncio.sleep(2)
        return audio_response()

    net = FakeNet({"default": audio_response()})
    net.factory = lambda pinned: httpx.MockTransport(slow)  # type: ignore[assignment]
    resolver, _ = make_resolver({"audio.example": [PUBLIC]})
    with pytest.raises((asyncio.TimeoutError, sd.RemoteFetchFailed)):
        run(fetcher(tmp_path, net, resolver, total_timeout=0.3).fetch("http://audio.example/ref.wav"))


# -- secure defaults ---------------------------------------------------------------


def test_policy_defaults_are_conservative():
    """Defaults are part of the security contract: a future edit must not loosen them."""
    policy = sd.RemoteAudioPolicy()
    assert policy.schemes == ("http", "https")
    assert policy.allowed_ports == frozenset({80, 443})
    assert policy.allow_private_network is False
    assert policy.allow_https_downgrade is False
    assert policy.allowed_hosts == frozenset()
    assert 0 < policy.max_bytes <= 64 * 1024 * 1024
    assert 0 <= policy.max_redirects <= 5
    assert policy.max_concurrency <= 32
    assert policy.tls_ca_file is None
    assert ".wav" in policy.allowed_suffixes and ".mp3" in policy.allowed_suffixes
    assert any(ct.startswith("audio/") for ct in policy.allowed_content_types)


def test_default_body_limit_is_enforced(tmp_path):
    """The default byte budget must actually stop an oversized stream."""
    limit = sd.RemoteAudioPolicy().max_bytes
    net = FakeNet({"default": audio_response(b"\x00" * (limit + 1))})
    resolver, _ = make_resolver({"audio.example": [PUBLIC]})
    with pytest.raises(sd.RemoteFetchFailed):
        run(fetcher(tmp_path, net, resolver).fetch("http://audio.example/ref.wav"))
    assert list(tmp_path.iterdir()) == []


# -- helper contract ------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        ("http://a/b.wav", True),
        ("https://a/b.wav", True),
        ("HTTPS://A/B.WAV", True),
        ("file:///etc/passwd", False),
        ("/srv/audio/ref.wav", False),
        ("C:\\audio\\ref.wav", False),
        ("", False),
        (None, False),
    ],
)
def test_is_remote(value, expected):
    assert sd.is_remote(value) is expected
