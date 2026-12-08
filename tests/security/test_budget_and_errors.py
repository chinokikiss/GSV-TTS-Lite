"""Budget, queue-deadline and error-hygiene tests.

These target the three defects that per-instance testing missed:
  1. ``fetch_audio()`` builds a fetcher per call, so a per-instance semaphore enforces
     nothing -- the limit has to be shared process-wide.
  2. ``total_timeout`` must cover time spent waiting for a slot.
  3. Exceptions may carry hostnames/addresses for logs, but responses must not.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from API import secure_download as sd  # noqa: E402

WAV = b"RIFF$\x00\x00\x00WAVEfmt "


async def resolve_public(host: str, port: int) -> list[str]:
    return ["93.184.216.34"]


async def resolve_loopback(host: str, port: int) -> list[str]:
    return ["127.0.0.1"]


def make_policy(**overrides) -> sd.RemoteAudioPolicy:
    base = dict(
        allow_private_network=True,
        allowed_ports=frozenset({80, 443, 8080}),
        total_timeout=10.0,
        queue_timeout=5.0,
    )
    base.update(overrides)
    return sd.RemoteAudioPolicy(**base)


def hanging_transport(release: asyncio.Event, state: dict):
    async def handler(request: httpx.Request) -> httpx.Response:
        state["active"] += 1
        state["peak"] = max(state["peak"], state["active"])
        try:
            await release.wait()
        finally:
            state["active"] -= 1
        return httpx.Response(200, headers={"content-type": "audio/wav"}, content=WAV)

    return lambda _pinned: httpx.MockTransport(handler)


# -- 1. process-wide budget -------------------------------------------------------------


def test_budget_is_shared_across_fetch_audio_calls(tmp_path):
    """Five separate ``fetch_audio`` calls must not exceed the policy's limit.

    No budget is passed in: the test exercises the *default* wiring, so a per-instance
    semaphore (the defect under review) fails it.
    """
    limit = 3
    state = {"active": 0, "peak": 0}
    policy = make_policy(max_concurrency=limit)

    async def scenario() -> int:
        release = asyncio.Event()
        tasks = [
            asyncio.create_task(
                sd.fetch_audio(
                    "http://audio.example/ref.wav",
                    policy=policy,
                    download_dir=tmp_path,
                    resolver=resolve_public,
                    transport=hanging_transport(release, state),
                )
            )
            for _ in range(5)
        ]
        await asyncio.sleep(0.15)
        observed_peak = state["peak"]
        release.set()
        await asyncio.gather(*tasks)
        return observed_peak

    peak = asyncio.run(scenario())
    assert peak == limit, f"in-flight transfers peaked at {peak} with a limit of {limit}"
    shared = sd.shared_budget(limit)
    assert shared.in_flight == 0
    assert shared.peak_in_flight >= 1


def test_default_shared_budget_is_reused_across_instances():
    left = sd.shared_budget(4)
    right = sd.shared_budget(4)
    other = sd.shared_budget(5)
    assert left is right
    assert left is not other


def test_fetcher_uses_shared_budget_by_default():
    fetcher = sd.SecureFetcher(policy=make_policy(max_concurrency=3))
    assert fetcher.budget is sd.shared_budget(3)


# -- 2. queue wait counts against the deadline ------------------------------------------


def test_queue_wait_counts_against_total_timeout(tmp_path):
    budget = sd.DownloadBudget(1)
    holder_policy = make_policy(max_concurrency=1, total_timeout=10.0, queue_timeout=None)
    waiter_policy = make_policy(max_concurrency=1, total_timeout=0.2, queue_timeout=None)

    async def scenario() -> tuple[float, str]:
        release = asyncio.Event()
        state = {"active": 0, "peak": 0}
        transport = hanging_transport(release, state)
        holder = asyncio.create_task(
            sd.fetch_audio(
                "http://audio.example/hold.wav",
                policy=holder_policy,
                download_dir=tmp_path,
                resolver=resolve_public,
                transport=transport,
                budget=budget,
            )
        )
        await asyncio.sleep(0.1)
        started = time.perf_counter()
        with pytest.raises(sd.RemoteFetchFailed) as excinfo:
            await sd.fetch_audio(
                "http://audio.example/wait.wav",
                policy=waiter_policy,
                download_dir=tmp_path,
                resolver=resolve_public,
                transport=transport,
                budget=budget,
            )
        elapsed = time.perf_counter() - started
        release.set()
        await holder
        return elapsed, str(excinfo.value)

    elapsed, detail = asyncio.run(asyncio.wait_for(scenario(), timeout=5.0))
    assert elapsed < 0.5, f"waiter blocked {elapsed:.2f}s despite a 0.2s total timeout"
    assert "timed out" in detail.lower() or "timeout" in detail.lower()
    assert budget.in_flight == 0


def test_queue_full_rejects_immediately(tmp_path):
    budget = sd.DownloadBudget(1)
    policy = make_policy(max_concurrency=1, max_waiting=1, total_timeout=10.0, queue_timeout=0.3)

    async def scenario() -> tuple[int, float]:
        release = asyncio.Event()
        state = {"active": 0, "peak": 0}
        transport = hanging_transport(release, state)
        holder = asyncio.create_task(
            sd.fetch_audio(
                "http://audio.example/hold.wav",
                policy=policy,
                download_dir=tmp_path,
                resolver=resolve_public,
                transport=transport,
                budget=budget,
            )
        )
        await asyncio.sleep(0.1)
        started = time.perf_counter()
        waiters = [
            asyncio.create_task(
                sd.fetch_audio(
                    f"http://audio.example/wait{index}.wav",
                    policy=policy,
                    download_dir=tmp_path,
                    resolver=resolve_public,
                    transport=transport,
                    budget=budget,
                )
            )
            for index in range(3)
        ]
        results = await asyncio.gather(*waiters, return_exceptions=True)
        elapsed = time.perf_counter() - started
        release.set()
        await holder
        rejected = sum(
            1
            for result in results
            if isinstance(result, sd.RemoteFetchFailed) and "queue is full" in str(result)
        )
        assert all(isinstance(result, BaseException) for result in results), (
            "a request was served although the slot was occupied and the queue was full"
        )
        return rejected, elapsed

    rejected, elapsed = asyncio.run(asyncio.wait_for(scenario(), timeout=5.0))
    assert rejected >= 1, "no request was rejected although the waiting queue was full"
    assert elapsed < 0.6, f"rejections took {elapsed:.2f}s instead of failing fast"


# -- 3. error hygiene -------------------------------------------------------------------


def test_public_detail_hides_internal_information(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="API.secure_download")
    fetcher = sd.SecureFetcher(
        policy=make_policy(allowed_ports=frozenset({8080}), allow_private_network=False),
        download_dir=tmp_path,
        resolver=resolve_loopback,
    )

    with pytest.raises(sd.RemoteAccessDenied) as excinfo:
        asyncio.run(fetcher.fetch("http://internal-audio.example:8080/secret/path.wav"))
    exc = excinfo.value

    public = exc.public_detail
    for secret_fragment in ("internal-audio.example", "127.0.0.1", "8080", "secret"):
        assert secret_fragment not in public, f"{secret_fragment!r} leaked into {public!r}"
    assert exc.correlation_id in public

    # the internal detail exists, is log-only, and is correlated with the public message
    assert "internal-audio.example" in str(exc)
    assert exc.correlation_id in caplog.text
    assert "internal-audio.example" in caplog.text


def test_public_messages_are_stable_per_error_class():
    denied = sd.RemoteAccessDenied("scheme not allowed: file")
    failed = sd.RemoteFetchFailed("upstream status 500 for host x")
    assert denied.public_detail.startswith(sd.RemoteAccessDenied.public_message)
    assert failed.public_detail.startswith(sd.RemoteFetchFailed.public_message)
    assert denied.correlation_id != failed.correlation_id


def test_fetch_failure_public_detail_hides_transport_text(tmp_path):
    async def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("[WinError 10061] connection refused: audio.example:8080")

    fetcher = sd.SecureFetcher(
        policy=make_policy(),
        download_dir=tmp_path,
        resolver=resolve_public,
        transport=lambda _p: httpx.MockTransport(boom),
    )
    with pytest.raises(sd.RemoteFetchFailed) as excinfo:
        asyncio.run(fetcher.fetch("http://audio.example:8080/ref.wav"))
    assert "audio.example" not in excinfo.value.public_detail
    assert "audio.example" in str(excinfo.value)
