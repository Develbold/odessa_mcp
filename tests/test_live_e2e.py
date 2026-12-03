"""Gated live E2E: the short-tool sequence against odessa3.org over stdio.

Skipped by default and never run in CI. Only run this deliberately, with
``ODESSA_LIVE_TESTS=1`` and ``ODESSA_LIVE_TEST_CONTACT`` set to a real contact
string (the odessa_tool convention) -- this file never hardcodes a contact and
keeps the operator value out of the tracked tree.

Test subject: Karl Stumpp (1896-1982), the long-dead historian and chronicler
of the Bessarabian Germans, i.e. odessa_tool's canonical gated live subject.
The carried caveat is explicit: no documented subject is proven to exercise
the complete fact set, so a live run that completes without every served
collection and every fact family is classified ``degraded`` and skipped rather
than presented as full live acceptance (E11/N5). The complete fact set itself
is pinned offline in ``tests/test_replay_acceptance.py``.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_replay_acceptance import (  # noqa: E402 - shared acceptance rules
    _classify,
    _sidecar_records,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

LIVE_SUBJECT_GIVEN = "Karl"
LIVE_SUBJECT_SURNAME = "Stumpp"

# A full live crawl is deliberately slow (1 s polite delay), so the wait is a
# deadline, not a tight timeout: a run still going at the deadline is
# classified degraded instead of failed, because site speed must never turn
# acceptance into a false pass or a false failure.
LIVE_RUN_DEADLINE_SECONDS = 900
LIVE_POLL_SECONDS = 2.0

pytestmark = pytest.mark.skipif(
    not os.environ.get("ODESSA_LIVE_TESTS"),
    reason=(
        "Live network test against odessa3.org; set ODESSA_LIVE_TESTS=1 to run."
    ),
)

LAUNCHER_SOURCE = textwrap.dedent(
    '''\
    """Live launcher: the real stdio server with operator config and temp state."""
    import os
    from pathlib import Path

    import odessa_mcp.config
    import odessa_mcp.crawl
    import odessa_mcp.gate
    import odessa_mcp.tools as tools

    state_dir = Path(os.environ["ODESSA_MCP_TEST_STATE"])
    odessa_mcp.config.ENV_PATH = Path(os.environ["ODESSA_MCP_TEST_ENV"])
    odessa_mcp.crawl.RUN_STATE_ROOT = state_dir / "runs"
    odessa_mcp.gate.STATE_DIR = state_dir
    odessa_mcp.gate.TOKEN_DIR = state_dir / "confirm"
    tools.STATE_ROOT = state_dir / "tool_runs"
    tools.LOCK_PATH = state_dir / "crawl-slot.lock"

    from odessa_mcp.server import main

    main()
    '''
)


async def _call(
    session: ClientSession, name: str, arguments: dict[str, Any]
) -> tuple[dict[str, Any], str]:
    result = await session.call_tool(name, arguments)
    assert not getattr(result, "is_error", False), result
    text = result.content[0].text
    return json.loads(text), text


async def _poll_until_terminal(
    session: ClientSession, run_id: str
) -> dict[str, Any]:
    """Poll the persisted run state until terminal or the live deadline."""
    loops = int(LIVE_RUN_DEADLINE_SECONDS / LIVE_POLL_SECONDS)
    for _ in range(loops):
        payload, _ = await _call(session, "extract_status", {"run_id": run_id})
        if payload["status"] in {"complete", "failed", "interrupted", "unknown"}:
            return payload
        await asyncio.sleep(LIVE_POLL_SECONDS)
    return {"run_id": run_id, "status": "still_running", "request_count": 0}


def _assert_result_contract(result: dict[str, Any]) -> None:
    """The contracted envelope and its quotation-first fact records."""
    assert set(result) >= {
        "run_id",
        "request_count",
        "match_status",
        "collections",
        "facts",
    }
    assert isinstance(result["request_count"], int)
    assert result["match_status"] in {"matched", "no_match"}

    collections = result["collections"]
    # Every reference collection is named; a site-side addition is kept too,
    # so the live surface may report more than the reference 16.
    assert len(collections) >= 16
    for collection in collections:
        assert set(collection) == {"name", "status"}
        assert collection["name"]
        assert collection["status"] in {"searched", "unfetchable", "unsearched"}

    for fact in result["facts"]:
        assert set(fact) == {
            "fact_id",
            "person_id",
            "field",
            "value",
            "document_url",
            "quotation",
            "note",
        }
        assert fact["fact_id"]
        assert fact["person_id"]
        assert fact["field"]
        assert fact["value"]
        assert fact["document_url"].startswith("http")
        assert fact["quotation"]


def test_live_short_tool_sequence_for_karl_stumpp(tmp_path: Path) -> None:
    contact = os.environ.get("ODESSA_LIVE_TEST_CONTACT")
    if not contact:
        pytest.skip(
            "Set ODESSA_LIVE_TEST_CONTACT to a real contact string to run this test."
        )

    workdir = tmp_path / "run"
    workdir.mkdir()

    scripts = tmp_path / "launcher"
    scripts.mkdir()
    launcher = scripts / "live_server.py"
    launcher.write_text(LAUNCHER_SOURCE, encoding="utf-8")
    env_file = tmp_path / "live.env"
    env_file.write_text(f"ODESSA_CONTACT={contact}\n", encoding="utf-8")
    state_dir = tmp_path / "state"

    params = StdioServerParameters(
        command=sys.executable,
        args=[str(launcher)],
        env={
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT),
            "ODESSA_MCP_TEST_STATE": str(state_dir),
            "ODESSA_MCP_TEST_ENV": str(env_file),
        },
        cwd=str(workdir),
    )
    errlog = tmp_path / "server-stderr.txt"
    outcome: dict[str, Any] = {}

    async def drive() -> None:
        with errlog.open("w", encoding="utf-8") as errors:
            async with stdio_client(params, errlog=errors) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    disclosed, _ = await _call(session, "disclose", {})
                    outcome["disclosed"] = disclosed
                    assert "odessa3.org" in disclosed["disclosure"]
                    assert "not configured" not in disclosed["disclosure"]

                    started, _ = await _call(
                        session,
                        "extract_start",
                        {
                            "given_name": LIVE_SUBJECT_GIVEN,
                            "surname": LIVE_SUBJECT_SURNAME,
                            "run_id": disclosed["run_id"],
                            "confirm_token": disclosed["confirm_token"],
                        },
                    )
                    outcome["started"] = started
                    outcome["status"] = await _poll_until_terminal(
                        session, disclosed["run_id"]
                    )
                    if outcome["status"]["status"] == "complete":
                        outcome["result"], _ = await _call(
                            session,
                            "extract_result",
                            {"run_id": disclosed["run_id"]},
                        )

    asyncio.run(drive())

    assert outcome["started"]["status"] == "running"
    assert outcome["started"]["request_count"] == 0
    status = outcome["status"]

    if status["status"] != "complete":
        pytest.skip(
            f"live run for {LIVE_SUBJECT_GIVEN} {LIVE_SUBJECT_SURNAME} ended "
            f"{status['status']!r} with {status['request_count']} requests; "
            "not full live acceptance"
        )

    result = outcome["result"]
    _assert_result_contract(result)
    assert result["request_count"] > 0, "a live run must report its request count"

    records = _sidecar_records(state_dir, outcome["disclosed"]["run_id"])
    classification, reasons = _classify(
        result, records, LIVE_SUBJECT_GIVEN, LIVE_SUBJECT_SURNAME
    )
    if classification != "full":
        pytest.skip(
            "live run classified degraded, never full live acceptance (E11/N5): "
            + "; ".join(reasons)
        )

    # Full live acceptance: every collection was served and the complete fact
    # set is present, each fact carrying its quotation and document URL.
    assert result["match_status"] == "matched"
    assert result["facts"], "a full live acceptance returned no facts"
    assert not any(
        collection["status"] in {"unfetchable", "unsearched"}
        for collection in result["collections"]
    )
