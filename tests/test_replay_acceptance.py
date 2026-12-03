"""Offline acceptance: a seeded synthetic cache replays the complete fact set.

The live E2E (``tests/test_live_e2e.py``) is env-gated and may be skipped, so
acceptance must also run where odessa3.org is unreachable or has changed. This
module builds a fresh, no-network replay: the real odessa_tool crawl runs
against the real on-disk HTTP response cache, whose entries are seeded from the
reviewed synthetic fixtures below -- never from an operator's pre-existing
cache. Every request the crawl makes must hit that cache; a miss reaches a
transport sentinel that refuses the request instead of opening a socket, so a
partial replay fails loudly rather than degrading silently.

The fixture family is committed with the tests and exercises the complete
fact set the milestone promises: birth and death, parents, siblings, children,
marriage, and emigration. The server is launched as a real stdio process
(``python`` + the odessa_mcp entry point), driven through the short-tool
sequence, and the result is classified against the live E2E's acceptance rule
(E11/N5): a run that did not discover the site's whole collection map, names an
unfetchable collection, persists a partial-termination record, or returns an
incomplete fact set is ``degraded`` and never counts as full acceptance.

All names, places, and URLs here are synthetic (INV-05); every URL is
``example.invalid``.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import textwrap
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from odessa_tool.cache_store import cache_key, write_entry
from odessa_tool.config import ODESSA_CATEGORIES, ODESSA_SEARCH_PAGE
from odessa_tool.site import parse_search_form

REPO_ROOT = Path(__file__).resolve().parents[1]

SYNTHETIC_CONTACT = "synthetic-contact@example.invalid"

FULL_SHEET_URL = "https://example.invalid/fixtures/anna-family-sheet.txt"
PARENTS_SHEET_URL = "https://example.invalid/fixtures/anna-parents-sheet.txt"

# The subject's own family sheet: her birth and death, her spouse and the
# recorded marriage, her parents, and her children (one of whom emigrated).
FULL_SHEET = (
    "Family group sheet extract, Wittenberg (R. Beispiel)\n"
    "\n"
    "husband:   Keller         Karl          2 Feb 1868 Wittenberg   d. 3 Mar 1940 in Wittenberg\n"
    "wife:      Beispiel       Anna          5 Apr 1872 Wittenberg   m. 27 Jan 1895 in Klein Bärenthal, d. 13 Jun 1943 in Wittenberg\n"
    "father:    Beispiel       Jakob         1 Jan 1840 Wittenberg\n"
    "mother:    Dornbrunn      Maria         3 Mar 1845 Wittenberg\n"
    "children:                  Otto          12 Jul 1898 Wittenberg\n"
    "                           Elfriede      1 Jan 1900 Wittenberg      to Canada\n"
)

# The subject as a child of her parents: her brother and sister give the
# sibling facts, and her own row states the emigration destination.
PARENTS_SHEET = (
    "Family group sheet extract, Wittenberg (R. Beispiel)\n"
    "\n"
    "husband:   Beispiel       Jakob         1 Jan 1840 Wittenberg   d. 11 Nov 1910 in Wittenberg\n"
    "wife:      Dornbrunn      Maria         3 Mar 1845 Wittenberg\n"
    "children:                  Anna          5 Apr 1872 Wittenberg      to Canada\n"
    "                           Marie         1 Jan 1875 Wittenberg\n"
)

DOCUMENTS = {
    FULL_SHEET_URL: FULL_SHEET,
    PARENTS_SHEET_URL: PARENTS_SHEET,
}

# Every person the crawl searches after reading the two fixture documents.
# Seeding an empty result page for each search name is what keeps the replay
# cache-only; a name this list misses raises at the transport sentinel and the
# collection is reported unfetchable instead of silently passing.
SEARCHED_NAMES = (
    ("Anna", "Beispiel"),
    ("Jakob", "Beispiel"),
    ("Maria", "Dornbrunn"),
    ("Otto", "Keller"),
    ("Elfriede", "Keller"),
    ("Marie", "Beispiel"),
    ("Karl", "Keller"),
)

# Which fixture document each collection returns. Every other collection is
# seeded with a successful empty result page, so all 16 are genuinely searched.
HITS = {
    "Bessarabian Collection": {
        "Anna Beispiel": (FULL_SHEET_URL,),
        "Beispiel Anna": (FULL_SHEET_URL,),
    },
    "Family Histories": {
        "Anna Beispiel": (PARENTS_SHEET_URL,),
        "Beispiel Anna": (PARENTS_SHEET_URL,),
    },
}

SEARCH_FORM_HTML = (
    '<html><body><form action="/search" method="post">'
    '<input type="text" name="query">'
    '<select name="db">'
    + "".join(
        f'<option value="v{index}">{name}</option>'
        for index, name in enumerate(ODESSA_CATEGORIES)
    )
    + "</select>"
    '<input type="submit" value="Search">'
    "</form></body></html>"
)

PARTIAL_RUN_MARKERS = (
    "Request budget reached",
    "Request budget exhausted",
    "Failed to fetch document",
)

LAUNCHER_SOURCE = textwrap.dedent(
    '''\
    """Offline replay launcher: the real stdio server over a seeded cache."""
    import os
    from pathlib import Path

    import requests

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

    attempts = Path(os.environ["ODESSA_MCP_TEST_NETWORK"])

    def refuse_live_request(self, method, url, *args, **kwargs):
        with attempts.open("a", encoding="utf-8") as handle:
            handle.write(f"{method} {url}\\n")
        raise RuntimeError("live network disabled in the offline replay")

    requests.Session.request = refuse_live_request

    from odessa_mcp.server import main

    main()
    '''
)


def _cache_entry(url: str, text: str, content_type: str = "text/html") -> dict[str, Any]:
    return {
        "status_code": 200,
        "url": url,
        "text": text,
        "headers": {"Content-Type": f"{content_type}; charset=utf-8"},
        "request": {},
    }


def _results_page(document_urls: tuple[str, ...]) -> str:
    if not document_urls:
        return "<html><body><p>Synthetic empty result page.</p></body></html>"
    return (
        "<html><body>"
        + "".join(
            f'<dt><a href="{url}">Synthetic fixture document</a> '
            "Synthetic result for the fixture document.</dt>"
            for url in document_urls
        )
        + "</body></html>"
    )


def _seed_cache(
    cache_dir: Path,
    *,
    missing_collection: str | None = None,
    missing_document: str | None = None,
) -> None:
    """Write the synthetic cache the real crawl will replay from.

    The cache keys come from odessa_tool's own ``cache_store`` formula and the
    engine's own form parser, never a hand-rolled guess, so a miss means the
    fixture set changed and the transport sentinel must refuse it.
    """
    form = parse_search_form(SEARCH_FORM_HTML)
    write_entry(
        cache_dir,
        cache_key("GET", ODESSA_SEARCH_PAGE, None, None),
        _cache_entry(ODESSA_SEARCH_PAGE, SEARCH_FORM_HTML),
    )

    for given, surname in SEARCHED_NAMES:
        for query in (f"{given} {surname}", f"{surname} {given}"):
            for display, value in form["category_map"].items():
                if display == missing_collection:
                    continue
                data = {
                    form["query_field_name"]: query,
                    form["category_field_name"]: value,
                }
                hits = HITS.get(display, {}).get(query, ())
                write_entry(
                    cache_dir,
                    cache_key("POST", form["action_url"], None, data),
                    _cache_entry(form["action_url"], _results_page(hits)),
                )

    for url, text in DOCUMENTS.items():
        if url == missing_document:
            continue
        write_entry(
            cache_dir,
            cache_key("GET", url, None, None),
            _cache_entry(url, text, content_type="text/plain"),
        )


def _written_launcher(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Create the run directory, its synthetic .env, launcher, and spy paths."""
    scripts = tmp_path / "launcher"
    scripts.mkdir()
    launcher = scripts / "replay_server.py"
    launcher.write_text(LAUNCHER_SOURCE, encoding="utf-8")
    env_file = tmp_path / "synthetic.env"
    env_file.write_text(f"ODESSA_CONTACT={SYNTHETIC_CONTACT}\n", encoding="utf-8")
    network_log = tmp_path / "network_attempts.txt"
    state_dir = tmp_path / "state"
    return launcher, env_file, network_log, state_dir


def _server_params(
    workdir: Path,
    launcher: Path,
    env_file: Path,
    network_log: Path,
    state_dir: Path,
) -> StdioServerParameters:
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "ODESSA_MCP_TEST_STATE": str(state_dir),
        "ODESSA_MCP_TEST_ENV": str(env_file),
        "ODESSA_MCP_TEST_NETWORK": str(network_log),
    }
    return StdioServerParameters(
        command=sys.executable,
        args=[str(launcher)],
        env=env,
        cwd=str(workdir),
    )


async def _call(
    session: ClientSession, name: str, arguments: dict[str, Any]
) -> tuple[dict[str, Any], str]:
    result = await session.call_tool(name, arguments)
    assert not getattr(result, "is_error", False), result
    text = result.content[0].text
    return json.loads(text), text


async def _poll(
    session: ClientSession, run_id: str, attempts: int = 1200
) -> dict[str, Any]:
    for _ in range(attempts):
        payload, _ = await _call(session, "extract_status", {"run_id": run_id})
        if payload["status"] in {"complete", "failed", "interrupted", "unknown"}:
            return payload
        await asyncio.sleep(0.05)
    raise AssertionError(f"run {run_id} never reached a terminal status")


async def _run_once(
    session: ClientSession, given_name: str, surname: str
) -> tuple[
    dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], str
]:
    disclosed, _ = await _call(session, "disclose", {})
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
    status = await _poll(session, disclosed["run_id"])
    result, result_text = await _call(
        session, "extract_result", {"run_id": disclosed["run_id"]}
    )
    return disclosed, started, status, result, result_text


def _sidecar_records(state_dir: Path, run_id: str) -> list[dict[str, Any]]:
    """Read the engine's persisted progress records for one run."""
    path = state_dir / "runs" / f"{run_id}_sidecar.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    records: list[dict[str, Any]] = []
    for line in lines:
        if not line.strip():
            continue
        record = json.loads(line)
        if isinstance(record, dict):
            records.append(record)
    return records


def _classify(
    result: dict[str, Any],
    records: list[dict[str, Any]],
    given_name: str,
    surname: str,
) -> tuple[str, list[str]]:
    """Classify one acceptance run as ``full`` or ``degraded``.

    Full acceptance requires the site's whole collection map to have been
    discovered and every collection actually served, plus the complete fact
    set (all seven families) for the searched subject. Any ``unfetchable`` or
    ``unsearched`` collection, any missing fact family, and any persisted
    engine partial-termination marker makes the run degraded (E11/N5): an
    omitted collection is as partial as a failed one.
    """
    reasons: list[str] = []
    collections = result.get("collections") or []
    by_name = {
        collection.get("name"): collection.get("status")
        for collection in collections
        if isinstance(collection, dict)
    }
    if len(by_name) != len(ODESSA_CATEGORIES):
        reasons.append(
            f"expected {len(ODESSA_CATEGORIES)} named collections, got {len(by_name)}"
        )
    for name, status in by_name.items():
        if status == "unfetchable":
            reasons.append(f"collection {name!r} is unfetchable")
        elif status == "unsearched":
            reasons.append(f"collection {name!r} is unsearched")
        elif status != "searched":
            reasons.append(f"collection {name!r} has unknown status {status!r}")

    messages = [
        record.get("message", "")
        for record in records
        if record.get("event") == "progress"
    ]
    # The engine discovers the site's category map before searching. With the
    # never-truncate config (categories=[]) that map is the full set the search
    # loop walks; the sidecar's per-category outcome records then name the
    # served/failed collections, checked above. This is the positive evidence
    # that the run discovered the whole map rather than that every status says
    # "searched" -- a run that never got the form has no map to serve.
    if not any(message.startswith("  Categories found:") for message in messages):
        reasons.append("the run persisted no discovered-category record")

    facts = result.get("facts") or []
    if not facts:
        reasons.append("no sourced facts were returned")
    if result.get("match_status") not in {"matched", "no_match"}:
        reasons.append(f"unexpected match_status {result.get('match_status')!r}")

    subject_name = f"{given_name} {surname}"
    subject_id = facts[0].get("person_id") if facts else None
    families_present = {
        "birth": any(
            fact.get("field") in {"birth_year", "birth_place"}
            and fact.get("person_id") == subject_id
            for fact in facts
        ),
        "death": any(
            fact.get("field") in {"death_year", "death_place"}
            and fact.get("person_id") == subject_id
            for fact in facts
        ),
        "parents": any(
            fact.get("field") == "parent-child"
            and fact.get("person_id") != subject_id
            and fact.get("value") == subject_name
            for fact in facts
        ),
        "siblings": any(
            fact.get("field") == "sibling" and fact.get("person_id") == subject_id
            for fact in facts
        ),
        "children": any(
            fact.get("field") == "parent-child"
            and fact.get("person_id") == subject_id
            for fact in facts
        ),
        "marriages": any(
            fact.get("field") in {"marriage_year", "marriage_place"}
            and fact.get("person_id") == subject_id
            for fact in facts
        ),
        "emigration": any(
            fact.get("field") == "emigration_destination"
            and fact.get("person_id") == subject_id
            for fact in facts
        ),
    }
    for family, present in families_present.items():
        if not present:
            reasons.append(f"{family} facts are missing for {subject_name}")

    for marker in PARTIAL_RUN_MARKERS:
        if any(marker in message for message in messages):
            reasons.append(f"persisted partial-run marker: {marker!r}")

    return ("full" if not reasons else "degraded", reasons)


def _classifiable_result(*, unsearched: str | None = None) -> dict[str, Any]:
    """A minimal result carrying every family ``_classify`` checks."""
    subject = "subject"
    facts = [
        {"field": "birth_year", "person_id": subject},
        {"field": "death_year", "person_id": subject},
        {"field": "parent-child", "person_id": "father", "value": "Anna Beispiel"},
        {"field": "sibling", "person_id": subject},
        {"field": "parent-child", "person_id": subject},
        {"field": "marriage_year", "person_id": subject},
        {"field": "emigration_destination", "person_id": subject},
    ]
    return {
        "match_status": "matched",
        "collections": [
            {
                "name": name,
                "status": "unsearched" if name == unsearched else "searched",
            }
            for name in ODESSA_CATEGORIES
        ],
        "facts": facts,
    }


def _assert_complete_fact_set(result: dict[str, Any]) -> None:
    """Assert the seven-family fact set and its quotation-first contract."""
    assert result["match_status"] == "matched"
    facts = result["facts"]
    assert facts, "the replay returned no facts"

    for fact in facts:
        assert set(fact) == {
            "fact_id",
            "person_id",
            "field",
            "value",
            "document_url",
            "quotation",
            "note",
        }
        assert fact["quotation"], fact
        assert fact["document_url"], fact
        assert fact["quotation"] in DOCUMENTS[fact["document_url"]], fact

    subject_id = facts[0]["person_id"]
    subject_fields = {
        fact["field"]: fact for fact in facts if fact["person_id"] == subject_id
    }
    assert subject_fields["birth_year"]["value"] == "5 Apr 1872"
    assert subject_fields["birth_place"]["value"] == "Wittenberg"
    assert subject_fields["death_year"]["value"] == "13 Jun 1943"
    assert subject_fields["death_place"]["value"] == "Wittenberg"
    assert subject_fields["emigration_destination"]["value"] == "Canada"
    assert subject_fields["marriage_year"]["value"] == "27 Jan 1895"
    assert subject_fields["marriage_place"]["value"] == "Klein Bärenthal"

    parent_values = {
        fact["value"]
        for fact in facts
        if fact["field"] == "parent-child" and fact["value"] == "Anna Beispiel"
    }
    assert parent_values, "no parent edges point at the subject"
    child_values = {
        fact["value"]
        for fact in facts
        if fact["field"] == "parent-child" and fact["person_id"] == subject_id
    }
    assert {"Otto Keller", "Elfriede Keller"} <= child_values
    assert any(
        fact["field"] == "sibling"
        and fact["person_id"] == subject_id
        and fact["value"] == "Marie Beispiel"
        for fact in facts
    )
    assert any(
        fact["field"] == "spouse"
        and fact["person_id"] == subject_id
        and fact["value"] == "Karl Keller"
        for fact in facts
    )


def _no_network_attempts(network_log: Path) -> None:
    if not network_log.exists():
        return
    text = network_log.read_text(encoding="utf-8").strip()
    assert text == "", f"the replay attempted live requests:\n{text}"


def test_seeded_cache_replay_returns_the_complete_sourced_fact_set(
    tmp_path: Path,
) -> None:
    """The full fixture family replays from the seeded cache with zero requests."""
    workdir = tmp_path / "run"
    workdir.mkdir()
    cache_dir = workdir / ".odessa_cache"
    _seed_cache(cache_dir)

    launcher, env_file, network_log, state_dir = _written_launcher(tmp_path)
    params = _server_params(workdir, launcher, env_file, network_log, state_dir)
    errlog = tmp_path / "server-stderr.txt"
    outcome: dict[str, Any] = {}

    async def drive() -> None:
        with errlog.open("w", encoding="utf-8") as errors:
            async with stdio_client(params, errlog=errors) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    (
                        outcome["disclosed"],
                        outcome["started"],
                        outcome["status"],
                        outcome["result"],
                        outcome["result_text"],
                    ) = await _run_once(session, "Anna", "Beispiel")

    asyncio.run(asyncio.wait_for(drive(), timeout=120))

    result = outcome["result"]
    assert outcome["started"]["status"] == "running"
    assert outcome["started"]["request_count"] == 0
    assert outcome["status"]["status"] == "complete"
    assert outcome["status"]["request_count"] == 0
    assert result["request_count"] == 0, "the replay spent live requests"
    _assert_complete_fact_set(result)
    assert len(result["collections"]) == len(ODESSA_CATEGORIES)
    # Per-category served evidence from the engine-side sidecar: a fully
    # served all-collections run reports every collection searched, so it
    # stays ``full`` instead of misreporting as degraded.
    assert {
        collection["status"] for collection in result["collections"]
    } == {"searched"}, result["collections"]

    # E3's encoding rule holds through the replay as well: the umlaut in the
    # statement place is the document's own character, never a JSON escape.
    assert "Klein Bärenthal" in outcome["result_text"]
    assert "\\u00e4" not in outcome["result_text"]

    records = _sidecar_records(state_dir, outcome["disclosed"]["run_id"])
    assert any(
        record.get("event") == "finished" and record.get("request_count") == 0
        for record in records
    )
    assert any(record.get("event") == "document" for record in records)
    messages = [
        record.get("message", "")
        for record in records
        if record.get("event") == "progress"
    ]
    assert any(message.startswith("  Categories found:") for message in messages)
    assert not any("Request failed" in message for message in messages)
    assert any(
        message.startswith("Crawl finished:")
        and "0 requests used" in message
        and "served from cache" in message
        for message in messages
    ), "the run did not report a cache-only request count"
    assert _classify(result, records, "Anna", "Beispiel") == ("full", [])

    _no_network_attempts(network_log)
    stderr = errlog.read_text(encoding="utf-8")
    assert "5 Apr 1872" not in stderr
    assert "Klein Bärenthal" not in stderr
    assert FULL_SHEET_URL in stderr


def test_an_unsearched_collection_makes_the_run_degraded() -> None:
    """A collection the run never searched is degradation, never full.

    ``unfetchable`` is not the only partial-service shape: a run whose
    collection was omitted entirely leaves it ``unsearched``. Both must keep
    acceptance away from full (E11/N5); the classifier only looked at
    ``unfetchable`` before.
    """
    result = _classifiable_result(unsearched="Cemetery Records")
    records = [{"event": "progress", "message": "  Categories found: 16"}]

    classification, reasons = _classify(result, records, "Anna", "Beispiel")

    assert classification == "degraded", reasons
    assert any(
        "Cemetery Records" in reason and "unsearched" in reason for reason in reasons
    ), reasons


def test_an_unfetchable_collection_makes_the_run_degraded(
    tmp_path: Path,
) -> None:
    """One failed collection is named and never counted as full acceptance."""
    workdir = tmp_path / "run"
    workdir.mkdir()
    cache_dir = workdir / ".odessa_cache"
    _seed_cache(cache_dir, missing_collection="Cemetery Records")

    launcher, env_file, network_log, state_dir = _written_launcher(tmp_path)
    params = _server_params(workdir, launcher, env_file, network_log, state_dir)
    errlog = tmp_path / "server-stderr.txt"
    outcome: dict[str, Any] = {}

    async def drive() -> None:
        with errlog.open("w", encoding="utf-8") as errors:
            async with stdio_client(params, errlog=errors) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    (
                        outcome["disclosed"],
                        outcome["started"],
                        outcome["status"],
                        outcome["result"],
                        outcome["result_text"],
                    ) = await _run_once(session, "Anna", "Beispiel")

    asyncio.run(asyncio.wait_for(drive(), timeout=120))

    result = outcome["result"]
    assert outcome["status"]["status"] == "complete"
    by_name = {
        collection["name"]: collection["status"]
        for collection in result["collections"]
    }
    assert by_name["Cemetery Records"] == "unfetchable"
    assert all(
        status == "searched"
        for name, status in by_name.items()
        if name != "Cemetery Records"
    )

    # The fact set can still be complete while acceptance is not: a partial
    # site service must classify degraded regardless (E11/N5).
    _assert_complete_fact_set(result)
    records = _sidecar_records(state_dir, outcome["disclosed"]["run_id"])
    classification, reasons = _classify(result, records, "Anna", "Beispiel")
    assert classification == "degraded"
    assert any("Cemetery Records" in reason for reason in reasons)

    # The only blocked requests were the missing collection's searches; no
    # document or form request ever left the seeded cache.
    attempted = network_log.read_text(encoding="utf-8")
    assert attempted
    assert "example.invalid" not in attempted


def test_a_missing_replay_document_makes_the_run_degraded(
    tmp_path: Path,
) -> None:
    """A partially served fact set is degraded, not a full acceptance."""
    workdir = tmp_path / "run"
    workdir.mkdir()
    cache_dir = workdir / ".odessa_cache"
    _seed_cache(cache_dir, missing_document=PARENTS_SHEET_URL)

    launcher, env_file, network_log, state_dir = _written_launcher(tmp_path)
    params = _server_params(workdir, launcher, env_file, network_log, state_dir)
    errlog = tmp_path / "server-stderr.txt"
    outcome: dict[str, Any] = {}

    async def drive() -> None:
        with errlog.open("w", encoding="utf-8") as errors:
            async with stdio_client(params, errlog=errors) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    (
                        outcome["disclosed"],
                        outcome["started"],
                        outcome["status"],
                        outcome["result"],
                        outcome["result_text"],
                    ) = await _run_once(session, "Anna", "Beispiel")

    asyncio.run(asyncio.wait_for(drive(), timeout=120))

    result = outcome["result"]
    assert outcome["status"]["status"] == "complete"
    records = _sidecar_records(state_dir, outcome["disclosed"]["run_id"])
    classification, reasons = _classify(result, records, "Anna", "Beispiel")
    assert classification == "degraded"
    assert any("siblings" in reason for reason in reasons)
    assert any("emigration" in reason for reason in reasons)
    assert any("Failed to fetch document" in reason for reason in reasons)

    # The missing document was requested through the transport sentinel, which
    # refused it: no live site request was made.
    attempted = network_log.read_text(encoding="utf-8")
    assert f"GET {PARENTS_SHEET_URL}" in attempted
