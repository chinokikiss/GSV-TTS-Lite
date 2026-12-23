"""Platform-specific addresses that ``is_global`` alone lets through.

168.63.129.16 (Azure WireServer / Azure DNS) is globally routable by IANA rules, so the
address-class check accepts it. The default policy must refuse it before any transport is
built.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from API import secure_download as sd  # noqa: E402

WAV = b"RIFF$\x00\x00\x00WAVEfmt "


def resolver_for(addresses: list[str]):
    async def resolve(host: str, port: int) -> list[str]:
        return addresses

    return resolve


def recording_transport(reached: list[str]):
    def factory(pinned: httpx.URL) -> httpx.AsyncBaseTransport:
        reached.append(str(pinned))

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, headers={"content-type": "audio/wav"}, content=WAV
            )

        return httpx.MockTransport(handler)

    return factory


@pytest.mark.parametrize(
    "address",
    [
        "168.63.129.16",
        "::ffff:168.63.129.16",  # IPv4-mapped IPv6 form
    ],
)
@pytest.mark.parametrize("policy_kwargs", [{}, {"allow_private_network": True}])
def test_azure_wireserver_refused_before_transport(tmp_path, address, policy_kwargs):
    reached: list[str] = []
    fetcher = sd.SecureFetcher(
        policy=sd.RemoteAudioPolicy(**policy_kwargs),
        download_dir=tmp_path,
        resolver=resolver_for([address]),
        transport=recording_transport(reached),
    )
    with pytest.raises(sd.RemoteAccessDenied) as excinfo:
        asyncio.run(fetcher.fetch("http://168.63.129.16/?comp=versions"))
    assert "blocked" in str(excinfo.value)
    assert reached == [], "the transport must not be reached for a blocked platform address"


def test_hostname_resolving_to_wireserver_is_refused(tmp_path):
    """The check is on the resolved address, not on the literal URL."""
    reached: list[str] = []
    fetcher = sd.SecureFetcher(
        policy=sd.RemoteAudioPolicy(),
        download_dir=tmp_path,
        resolver=resolver_for(["168.63.129.16"]),
        transport=recording_transport(reached),
    )
    with pytest.raises(sd.RemoteAccessDenied):
        asyncio.run(fetcher.fetch("http://audio.example/ref.wav"))
    assert reached == []


def test_blocklist_wins_over_host_allowlist(tmp_path):
    """Even an explicitly trusted host must not reach a platform service address."""
    reached: list[str] = []
    fetcher = sd.SecureFetcher(
        policy=sd.RemoteAudioPolicy(allowed_hosts=frozenset({"audio.example"})),
        download_dir=tmp_path,
        resolver=resolver_for(["168.63.129.16"]),
        transport=recording_transport(reached),
    )
    with pytest.raises(sd.RemoteAccessDenied):
        asyncio.run(fetcher.fetch("http://audio.example/ref.wav"))
    assert reached == []


def test_blocked_networks_can_be_overridden_explicitly(tmp_path):
    reached: list[str] = []
    fetcher = sd.SecureFetcher(
        policy=sd.RemoteAudioPolicy(blocked_networks=()),
        download_dir=tmp_path,
        resolver=resolver_for(["168.63.129.16"]),
        transport=recording_transport(reached),
    )
    fetched = asyncio.run(fetcher.fetch("http://168.63.129.16/ref.wav"))
    assert fetched.bytes_written == len(WAV)
    assert reached and "168.63.129.16" in reached[0]


def test_default_policy_blocks_wireserver():
    assert "168.63.129.16/32" in sd.RemoteAudioPolicy().blocked_networks


@pytest.mark.parametrize(
    "address",
    [
        "192.88.99.1",       # Python 3.13 reports is_global=True for this range
        "100.64.0.1",
        "192.0.2.1",
        "198.18.0.1",
        "64:ff9b::7f00:1",
        "64:ff9b:1::7f00:1",
    ],
)
def test_default_special_use_ranges_are_blocked(address):
    policy = sd.RemoteAudioPolicy()
    blocked = sd._parse_networks(policy.blocked_networks)
    import ipaddress

    assert sd._address_blocked(ipaddress.ip_address(address), blocked), address


def test_192_88_99_1_never_reaches_transport(tmp_path):
    reached: list[str] = []
    fetcher = sd.SecureFetcher(
        policy=sd.RemoteAudioPolicy(),
        download_dir=tmp_path,
        resolver=resolver_for(["192.88.99.1"]),
        transport=recording_transport(reached),
    )
    with pytest.raises(sd.RemoteAccessDenied):
        asyncio.run(fetcher.fetch("http://audio.example/ref.wav"))
    assert reached == []
