"""SSRF-hardened fetching of remote reference audio.

Design notes
------------
The security boundary is the *connection*, not the URL string. Every hop is therefore:

  1. parsed and normalised (scheme, authority, no credentials, no odd ports),
  2. resolved with :func:`socket.getaddrinfo`,
  3. judged by *every* returned address (a single non-public address rejects the hop),
  4. connected to the exact address that was judged, with the original host preserved for
     the ``Host`` header and for TLS SNI/verification.

Step 4 is what makes DNS rebinding ineffective: the HTTP client never resolves the name a
second time, so it cannot be steered to a different address after validation. TLS
certificates are still verified against the original hostname (``sni_hostname`` extension).

Redirects are followed manually so that each hop is validated with the same rules, and the
caller never receives raw remote bytes: only a bounded temp file whose size, content type
and suffix passed the policy.

The module has no dependency beyond ``httpx`` (already required by ``API/requirements.txt``).
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import socket
import ssl
import tempfile
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Awaitable, Callable, Deque, Iterable
from urllib.parse import urljoin

import httpx

log = logging.getLogger(__name__)

DEFAULT_SCHEMES = ("http", "https")
DEFAULT_SUFFIXES = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".opus", ".aac"}
REDIRECT_STATUSES = {301, 302, 303, 307, 308}
# Addresses that are globally routable by IANA rules but belong to cloud/platform
# services that must never be reachable through this feature.
#   168.63.129.16  Azure WireServer (VM Agent <-> platform, TCP 80) and Azure DNS.
# ``is_global`` is True for this address, so an address-class check alone lets it
# through; the explicit denylist is what stops it. Pass ``blocked_networks=()`` to
# override.
DEFAULT_BLOCKED_NETWORKS = (
    "168.63.129.16/32",  # Azure WireServer / Azure DNS
    "192.88.99.0/24",    # deprecated 6to4 relay anycast
    "192.0.0.0/24",      # IETF protocol assignments
    "198.18.0.0/15",     # benchmarking
    "192.0.2.0/24",      # documentation
    "198.51.100.0/24",   # documentation
    "203.0.113.0/24",    # documentation
    "100.64.0.0/10",     # CGNAT
    "64:ff9b::/96",      # NAT64 well-known prefix
    "64:ff9b:1::/48",    # NAT64 local-use prefix
    "2001:db8::/32",     # documentation
)


class RemoteAudioError(Exception):
    """Base class for downloader failures.

    ``str(exc)`` / ``exc.detail`` may contain hostnames, resolved addresses and transport
    text: it is for logs only. Anything that reaches an HTTP response must use
    :attr:`public_detail`, which carries a fixed message plus a correlation id.
    """

    public_message = "remote audio unavailable"

    def __init__(self, detail: str = "", *, public_message: str | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.correlation_id = uuid.uuid4().hex[:12]
        if public_message is not None:
            self.public_message = public_message
        log.warning("remote audio error [%s]: %s", self.correlation_id, detail)

    @property
    def public_detail(self) -> str:
        return f"{self.public_message} (ref: {self.correlation_id})"


class RemoteAccessDenied(RemoteAudioError):
    """The destination, scheme or transport is not allowed by policy."""

    public_message = "remote audio URL rejected by policy"


class RemoteFetchFailed(RemoteAudioError):
    """The destination was allowed but the transfer did not complete safely."""

    public_message = "remote audio could not be retrieved"


class DownloadBudget:
    """Process-wide admission control for outbound audio downloads.

    Slots are counted under a thread lock and waiters are asyncio futures registered
    against their own event loop, so one budget can be shared by several threads that
    each run a different event loop (e.g. embedded servers, test harnesses, thread-per-
    loop workers). Fetchers built without an explicit budget share the budget for their
    limit, so ``max_concurrency`` bounds transfers across the whole process instead of
    one ``SecureFetcher`` instance.

    ``max_waiting`` bounds the wait queue only when no slot is free: a request that can
    start immediately is never rejected, even with ``max_waiting=0``.

    A multi-process deployment (``uvicorn --workers N``) gets N independent budgets;
    a cluster-wide cap has to come from the ingress / egress layer, not from here.
    """

    def __init__(self, limit: int) -> None:
        self.limit = max(1, int(limit))
        self._lock = threading.Lock()
        self._waiters: Deque[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = deque()
        self.in_flight = 0
        self.peak_in_flight = 0
        self.waiting = 0
        self.peak_waiting = 0

    async def acquire(self, max_waiting: int) -> None:
        loop = asyncio.get_running_loop()
        with self._lock:
            if self.in_flight < self.limit:
                self.in_flight += 1
                self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
                return
            if max_waiting >= 0 and self.waiting >= max_waiting:
                raise RemoteFetchFailed(
                    f"download queue is full ({self.waiting} waiting, limit {max_waiting})"
                )
            future: asyncio.Future[None] = loop.create_future()
            waiter = (loop, future)
            self._waiters.append(waiter)
            self.waiting += 1
            self.peak_waiting = max(self.peak_waiting, self.waiting)

        try:
            await future
        except BaseException:
            with self._lock:
                handed_off = future.done() and not future.cancelled()
                if not handed_off:
                    try:
                        self._waiters.remove(waiter)
                    except ValueError:
                        # release() already dequeued this waiter and accounted for it.
                        pass
                    else:
                        # Only the task that removes a queued waiter decrements waiting.
                        self.waiting -= 1
            if handed_off:
                # the slot was transferred to us just as we were cancelled: pass it on
                self.release()
            raise

    def release(self) -> None:
        while True:
            with self._lock:
                if self.in_flight <= 0:
                    raise RuntimeError("download budget released without an acquired slot")
                if not self._waiters:
                    self.in_flight -= 1
                    return
                loop, future = self._waiters.popleft()
                self.waiting -= 1
                if future.cancelled() or loop.is_closed():
                    continue

            try:
                loop.call_soon_threadsafe(self._grant, future)
                return
            except RuntimeError:
                # The loop may close after is_closed() but before scheduling. Skip it
                # iteratively so a long run of stale waiters cannot grow the call stack.
                continue

    def _grant(self, future: asyncio.Future[None]) -> None:
        if future.done():
            # cancelled after handoff: the slot must go to the next waiter
            self.release()
            return
        future.set_result(None)


_BUDGETS: dict[int, DownloadBudget] = {}
_BUDGETS_LOCK = threading.Lock()


def shared_budget(limit: int) -> DownloadBudget:
    """Return the process-wide budget for *limit* (one per distinct limit value)."""
    key = max(1, int(limit))
    # fetch_audio() can be entered from several threads/event loops. Protect the
    # check-create-store sequence so concurrent first callers cannot get separate
    # budgets for the same configured concurrency limit.
    with _BUDGETS_LOCK:
        budget = _BUDGETS.get(key)
        if budget is None:
            budget = DownloadBudget(key)
            _BUDGETS[key] = budget
        return budget


@dataclass(frozen=True)
class RemoteAudioPolicy:
    """Everything a deployment may tune without touching the download code."""

    schemes: tuple[str, ...] = DEFAULT_SCHEMES
    allowed_ports: frozenset[int] = frozenset({80, 443})
    allowed_hosts: frozenset[str] = frozenset()
    allow_private_network: bool = False
    max_bytes: int = 32 * 1024 * 1024
    max_redirects: int = 3
    allow_https_downgrade: bool = False
    allowed_suffixes: frozenset[str] = frozenset(DEFAULT_SUFFIXES)
    allowed_content_types: tuple[str, ...] = (
        "audio/",
        "application/octet-stream",
        "binary/octet-stream",
    )
    connect_timeout: float = 10.0
    read_timeout: float = 30.0
    total_timeout: float = 60.0
    queue_timeout: float | None = 15.0
    max_concurrency: int = 8
    max_waiting: int = 32
    tls_ca_file: str | None = None
    blocked_networks: tuple[str, ...] = DEFAULT_BLOCKED_NETWORKS

    def host_trusted(self, host: str) -> bool:
        return host.lower().rstrip(".") in self.allowed_hosts


@dataclass
class FetchedAudio:
    path: str
    bytes_written: int
    content_type: str
    final_url: str
    hops: list[str] = field(default_factory=list)


def is_remote(value: str | None) -> bool:
    """True when *value* looks like a remote reference rather than a filesystem path."""
    if not value:
        return False
    lowered = value.strip().lower()
    return lowered.startswith("http://") or lowered.startswith("https://")


def _split_host_port(url: httpx.URL) -> tuple[str, int]:
    if url.userinfo:
        raise RemoteAccessDenied("credentials in URL are not allowed")
    host = url.host
    if not host:
        raise RemoteAccessDenied("URL has no host")
    default_port = 443 if url.scheme == "https" else 80
    port = url.port if url.port is not None else default_port
    return host, int(port)


def _ip_is_public(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Reject anything that is not a globally routable unicast address."""
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            return _ip_is_public(address.ipv4_mapped)
        if address.sixtofour is not None:
            return _ip_is_public(address.sixtofour)
        if address.teredo is not None:
            return all(_ip_is_public(part) for part in address.teredo)
    if address.is_private or address.is_loopback or address.is_link_local:
        return False
    if address.is_multicast or address.is_reserved or address.is_unspecified:
        return False
    return address.is_global


@lru_cache(maxsize=32)
def _parse_networks(spec: tuple[str, ...]) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    return tuple(ipaddress.ip_network(entry.strip(), strict=False) for entry in spec if entry.strip())


def _address_blocked(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address,
    networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...],
) -> bool:
    """True when *address* (or an address embedded in an IPv6 form) is denylisted."""
    candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [address]
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            candidates.append(address.ipv4_mapped)
        if address.sixtofour is not None:
            candidates.append(address.sixtofour)
        if address.teredo is not None:
            candidates.extend(address.teredo)
    for candidate in candidates:
        for network in networks:
            if candidate.version == network.version and candidate in network:
                return True
    return False


Resolver = Callable[[str, int], Awaitable[list[str]]]


async def _default_resolver(host: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses: list[str] = []
    for family, _type, _proto, _canon, sockaddr in infos:
        if family not in (socket.AF_INET, socket.AF_INET6):
            continue
        if sockaddr[0] not in addresses:
            addresses.append(sockaddr[0])
    return addresses


class SecureFetcher:
    """Policy-enforcing remote audio fetcher.

    ``transport`` is injectable for tests; it receives the *pinned* request URL (host
    already replaced by the validated IP) and must return an ``httpx.AsyncBaseTransport``.
    """

    def __init__(
        self,
        policy: RemoteAudioPolicy | None = None,
        download_dir: str | Path | None = None,
        resolver: Resolver | None = None,
        transport: Callable[[httpx.URL], httpx.AsyncBaseTransport] | None = None,
        budget: DownloadBudget | None = None,
    ) -> None:
        self.policy = policy or RemoteAudioPolicy()
        self.download_dir = Path(download_dir or tempfile.mkdtemp(prefix="gsv_audio_"))
        self.download_dir.mkdir(parents=True, exist_ok=True)
        self.resolver = resolver or _default_resolver
        self.transport_factory = transport
        self.budget = budget or shared_budget(self.policy.max_concurrency)

    # -- validation ---------------------------------------------------------------

    def _validate_url(self, url: httpx.URL, previous: httpx.URL | None = None) -> tuple[str, int]:
        policy = self.policy
        if url.scheme not in policy.schemes:
            raise RemoteAccessDenied(f"scheme not allowed: {url.scheme}")
        if previous is not None:
            if previous.scheme == "https" and url.scheme == "http" and not policy.allow_https_downgrade:
                raise RemoteAccessDenied("redirect downgrades https to http")
        host, port = _split_host_port(url)
        if port not in policy.allowed_ports and not policy.host_trusted(host):
            raise RemoteAccessDenied(f"port not allowed: {port}")
        return host, port

    def _check_addresses(self, host: str, addresses: Iterable[str]) -> list[str]:
        policy = self.policy
        resolved = [ipaddress.ip_address(a) for a in addresses]
        if not resolved:
            raise RemoteFetchFailed(f"no address for {host}")
        blocked = _parse_networks(policy.blocked_networks)
        for address in resolved:
            if _address_blocked(address, blocked):
                raise RemoteAccessDenied(
                    f"{host} resolves to a blocked platform address {address}"
                )
        trusted = policy.host_trusted(host)
        if not policy.allow_private_network and not trusted:
            for address in resolved:
                if not _ip_is_public(address):
                    raise RemoteAccessDenied(
                        f"{host} resolves to non-public address {address}"
                    )
        return [str(a) for a in resolved]

    async def _resolve(self, host: str, port: int) -> list[str]:
        try:
            addresses = await self.resolver(host, port)
        except socket.gaierror as exc:
            raise RemoteFetchFailed(f"dns failure for {host}: {exc}") from exc
        return self._check_addresses(host, addresses)

    # -- transport ----------------------------------------------------------------

    def _build_request(self, url: httpx.URL, host: str, ip: str) -> httpx.Request:
        default_port = 443 if url.scheme == "https" else 80
        port = url.port if url.port is not None else default_port
        pinned = httpx.URL(
            scheme=url.scheme,
            host=ip,
            port=port,
            raw_path=url.raw_path,
        )
        # netloc preserves IPv6 brackets and only omits the scheme's default port.
        host_header = url.netloc.decode("ascii")
        return httpx.Request(
            "GET",
            pinned,
            headers={"Host": host_header, "User-Agent": "gsv-tts-lite/secure-download"},
            extensions={"sni_hostname": host},
        )

    def _transport(self, pinned: httpx.URL) -> httpx.AsyncBaseTransport:
        if self.transport_factory is not None:
            return self.transport_factory(pinned)
        # None -> certifi/system trust store; an explicit CA file -> dedicated SSLContext
        if self.policy.tls_ca_file:
            verify: bool | ssl.SSLContext = ssl.create_default_context(
                cafile=self.policy.tls_ca_file
            )
        else:
            verify = True
        return httpx.AsyncHTTPTransport(
            verify=verify,
            retries=0,
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=0),
        )

    def client(self, pinned: httpx.URL) -> httpx.AsyncClient:
        """Build the HTTP client used for one hop.

        Proxies are unsupported by design. ``trust_env=False`` keeps ambient
        environment / platform proxy configuration out of the request path, and an explicit
        pinned transport is always supplied. A proxy would resolve the hostname itself,
        which defeats connection pinning and re-opens the DNS-rebinding window.
        """
        return httpx.AsyncClient(
            transport=self._transport(pinned),
            follow_redirects=False,
            trust_env=False,
            timeout=httpx.Timeout(self.policy.read_timeout, connect=self.policy.connect_timeout),
        )

    # -- download -----------------------------------------------------------------

    async def fetch(self, url: str) -> FetchedAudio:
        hops: list[str] = []
        # total_timeout covers queue waiting *and* transfer; queue_timeout bounds only the
        # wait for a slot so a saturated budget fails fast instead of stalling for a minute.
        try:
            return await asyncio.wait_for(
                self._fetch_with_slot(url, hops), timeout=self.policy.total_timeout
            )
        except asyncio.TimeoutError as exc:
            raise RemoteFetchFailed(
                f"total timeout {self.policy.total_timeout}s exceeded"
            ) from exc

    async def _fetch_with_slot(self, url: str, hops: list[str]) -> FetchedAudio:
        policy, budget = self.policy, self.budget
        try:
            if policy.queue_timeout is None:
                await budget.acquire(policy.max_waiting)
            else:
                await asyncio.wait_for(
                    budget.acquire(policy.max_waiting), timeout=policy.queue_timeout
                )
        except asyncio.TimeoutError as exc:
            raise RemoteFetchFailed("timed out waiting for a download slot") from exc
        try:
            return await self._walk(url, hops)
        finally:
            budget.release()

    async def _walk(self, url: str, hops: list[str]) -> FetchedAudio:
        policy = self.policy
        current = httpx.URL(url)
        previous: httpx.URL | None = None
        for hop in range(policy.max_redirects + 1):
            host, port = self._validate_url(current, previous)
            addresses = await self._resolve(host, port)
            hops.append(str(current))

            request = self._build_request(current, host, addresses[0])
            async with self.client(request.url) as client:
                try:
                    async with client.stream(
                        "GET",
                        request.url,
                        headers=request.headers,
                        extensions=request.extensions,
                    ) as response:
                        location = response.headers.get("location")
                        if response.status_code in REDIRECT_STATUSES and location:
                            if hop == policy.max_redirects:
                                raise RemoteAccessDenied("too many redirects")
                            previous, current = current, httpx.URL(
                                urljoin(str(current), location)
                            )
                            continue
                        if response.status_code >= 400:
                            raise RemoteFetchFailed(f"upstream status {response.status_code}")
                        return await self._spool(response, current, host, hops)
                except httpx.HTTPError as exc:
                    # HTTPX exception text can contain the full URL, including signed
                    # query parameters. Keep diagnostics useful without logging secrets.
                    raise RemoteFetchFailed(
                        f"transport failure for {host}: {type(exc).__name__}"
                    ) from None

        raise RemoteAccessDenied("redirect budget exhausted")

    async def _spool(
        self, response: httpx.Response, url: httpx.URL, host: str, hops: list[str]
    ) -> FetchedAudio:
        policy = self.policy
        content_type = (response.headers.get("content-type") or "").split(";")[0].strip().lower()
        if content_type and not any(
            content_type.startswith(allowed) for allowed in policy.allowed_content_types
        ):
            raise RemoteAccessDenied(f"content-type not allowed: {content_type}")

        suffix = Path(url.path).suffix.lower()
        if suffix and suffix not in policy.allowed_suffixes:
            raise RemoteAccessDenied(f"suffix not allowed: {suffix}")

        handle, temp_path = tempfile.mkstemp(
            suffix=suffix or ".wav", prefix="ref_", dir=str(self.download_dir)
        )
        written = 0
        try:
            with os.fdopen(handle, "wb") as sink:
                async for chunk in response.aiter_bytes(64 * 1024):
                    written += len(chunk)
                    if written > policy.max_bytes:
                        raise RemoteFetchFailed(
                            f"body exceeds {policy.max_bytes} bytes limit"
                        )
                    sink.write(chunk)
            if written == 0:
                raise RemoteFetchFailed("empty body")
        except BaseException:
            Path(temp_path).unlink(missing_ok=True)
            raise

        log.info("fetched %.1f KiB from %s -> %s", written / 1024, host, temp_path)
        return FetchedAudio(
            path=temp_path,
            bytes_written=written,
            content_type=content_type or "application/octet-stream",
            final_url=str(url),
            hops=hops,
        )


async def fetch_audio(
    url: str,
    policy: RemoteAudioPolicy | None = None,
    download_dir: str | Path | None = None,
    resolver: Resolver | None = None,
    transport: Callable[[httpx.URL], httpx.AsyncBaseTransport] | None = None,
    budget: DownloadBudget | None = None,
) -> FetchedAudio:
    """Convenience wrapper used by the API entrypoints.

    A fetcher is created per call, so the concurrency limit must come from the shared
    process-wide budget (``budget`` defaults to ``shared_budget(policy.max_concurrency)``);
    a per-instance semaphore would never bind across calls.
    """
    fetcher = SecureFetcher(policy, download_dir, resolver, transport, budget)
    return await fetcher.fetch(url)
