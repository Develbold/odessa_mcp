"""E10 (held-out): acceptance reruns replay from the cache, never re-spending.

Two consecutive acceptance runs of the same seeded inputs must produce the
same sourced fact set and classification, and the second run must issue zero
live site requests. The cache is seeded once from the synthetic fixtures
committed with ``tests/test_replay_acceptance.py`` (never an operator's cache);
both runs then replay through the real odessa_tool HTTP cache while a transport
sentinel records and refuses any would-be live request.

The second run's evidence is deliberately independent of the first: the
persisted request count is zero, the transport sentinel log gains no line, and
every HTTP cache entry is byte-identical before and after. A cache miss cannot
be hidden: it reaches the sentinel, which refuses the request.
"""

from __future__ import annotations

import asyncio
import hashlib
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import stdio_client

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_replay_acceptance import (  # noqa: E402 - the sibling test's harness
    _assert_complete_fact_set,
    _call,
    _classify,
    _poll,
    _seed_cache,
    _server_params,
    _sidecar_records,
    _written_launcher,
)


def _http_cache_snapshot(cache_dir: Path) -> list[tuple[str, str]]:
    """Every top-level HTTP cache entry's name and bytes.

    ``odessa_tool`` also writes parser memo files under
    ``<cache_dir>/parsed_documents/``; those are derived artifacts, not HTTP
    responses, so they are outside this no-refetch assertion.
    """
    return sorted(
        (path.name, hashlib.sha256(path.read_bytes()).hexdigest())
        for path in cache_dir.iterdir()
        if path.is_file()
    )


async def _start_when_free(
    session: ClientSession,
    given_name: str,
    surname: str,
    disclosed: dict[str, Any],
    attempts: int = 200,
) -> dict[str, Any]:
    """Start one run, retrying only the structured busy refusal.

    The engine releases its checkout-wide crawl slot in the worker's
    ``finally`` after the completion state is persisted, so a poller can see
    ``complete`` while the slot is still held for an instant. ``busy`` does
    not consume the one-shot token, so retrying is safe.
    """
    for _ in range(attempts):
        started, _ = await _call(
            session,
            "extract_start",
            {
                "given_name": given_name,
                "surname": surname,
                "run_id": disclosed["run_id"],
                "confirm_token": disclosed["confirm_token"],
            },
        )
        if started["status"] != "busy":
            return started
        await asyncio.sleep(0.05)
    raise AssertionError(f"the crawl slot never freed for run {disclosed['run_id']}")


async def _acceptance_run(
    session: ClientSession, given_name: str, surname: str
) -> tuple[
    dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]
]:
    disclosed, _ = await _call(session, "disclose", {})
    started = await _start_when_free(session, given_name, surname, disclosed)
    status = await _poll(session, disclosed["run_id"])
    result, _ = await _call(session, "extract_result", {"run_id": disclosed["run_id"]})
    return disclosed, started, status, result


def test_two_acceptance_runs_replay_identically_and_spend_nothing(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "run"
    workdir.mkdir()
    cache_dir = workdir / ".odessa_cache"
    _seed_cache(cache_dir)
    seeded_cache = _http_cache_snapshot(cache_dir)

    launcher, env_file, network_log, state_dir = _written_launcher(tmp_path)
    params = _server_params(workdir, launcher, env_file, network_log, state_dir)
    errlog = tmp_path / "server-stderr.txt"
    outcome: dict[str, Any] = {}

    async def drive() -> None:
        with errlog.open("w", encoding="utf-8") as errors:
            async with stdio_client(params, errlog=errors) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()

                    first, first_started, first_status, first_result = (
                        await _acceptance_run(session, "Anna", "Beispiel")
                    )
                    second_before = (
                        network_log.read_text(encoding="utf-8")
                        if network_log.exists()
                        else ""
                    )

                    second, second_started, second_status, second_result = (
                        await _acceptance_run(session, "Anna", "Beispiel")
                    )
                    second_after = (
                        network_log.read_text(encoding="utf-8")
                        if network_log.exists()
                        else ""
                    )
                    outcome.update(
                        {
                            "first": (first, first_started, first_status, first_result),
                            "second": (
                                second,
                                second_started,
                                second_status,
                                second_result,
                            ),
                            "second_before": second_before,
                            "second_after": second_after,
                        }
                    )

    asyncio.run(asyncio.wait_for(drive(), timeout=180))

    first, first_started, first_status, first_result = outcome["first"]
    second, second_started, second_status, second_result = outcome["second"]

    for started in (first_started, second_started):
        assert started["status"] == "running"
        assert started["request_count"] == 0
    for status in (first_status, second_status):
        assert status["status"] == "complete"
        assert status["request_count"] == 0

    # Two consecutive runs of the same seeded inputs pass identically: the
    # run ids and tokens differ by design, the sourced result does not.
    assert first_result["facts"] == second_result["facts"]
    assert first_result["match_status"] == second_result["match_status"]
    assert first_result["collections"] == second_result["collections"]
    assert first_result["request_count"] == second_result["request_count"] == 0
    _assert_complete_fact_set(second_result)

    first_records = _sidecar_records(state_dir, first["run_id"])
    second_records = _sidecar_records(state_dir, second["run_id"])
    assert _classify(first_result, first_records, "Anna", "Beispiel") == ("full", [])
    assert _classify(second_result, second_records, "Anna", "Beispiel") == ("full", [])
    assert any(
        record.get("event") == "finished" and record.get("request_count") == 0
        for record in second_records
    )
    finished_messages = [
        record.get("message", "")
        for record in second_records
        if record.get("event") == "progress"
    ]
    assert any(
        message.startswith("Crawl finished:")
        and "0 requests used" in message
        and "served from cache" in message
        for message in finished_messages
    ), "the second run did not report a cache-only request count"

    # E10: the second acceptance run issues zero live requests and writes no
    # cache entry; it replayed the first run's inputs and double-spent nothing.
    assert outcome["second_before"] == ""
    assert outcome["second_after"] == outcome["second_before"]
    assert _http_cache_snapshot(cache_dir) == seeded_cache
