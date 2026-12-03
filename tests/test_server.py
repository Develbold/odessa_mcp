"""The MCP server surface: short tools, refusals, serialization, logging, stdio.

The sequence is never one blocking call: ``disclose`` issues the per-run token,
``extract_start`` starts one bounded crawl off the event loop and returns at
once, ``extract_status`` polls the persisted run state, and ``extract_result``
returns the serializer's flat sourced facts. Refusals (bad/reused token, empty
contact) happen before any crawl; concurrent starts serialize with a structured
busy result; budget exhaustion is a loud structured guard. All crawls here are
synthetic and offline — no test opens a socket to odessa3.org.
"""

from __future__ import annotations

import asyncio
import json
import logging
import multiprocessing
import os
import socket
import sys
import textwrap
import threading
from pathlib import Path
from typing import Any, Callable

import odessa_tool.crawl
import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from odessa_tool.config import ODESSA_CATEGORIES
from odessa_tool.http_client import RequestBudgetExceeded
from odessa_tool.graph import PersonGraph
from odessa_tool.models import Evidence, FactSource, Relationship
from odessa_tool.normalization import load_variant_table

import odessa_mcp.crawl as crawl_engine
import odessa_mcp.gate as gate
import odessa_mcp.server as server_module
import odessa_mcp.tools as tools_module
from odessa_mcp.config import Config
from odessa_mcp.tools import ToolService

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_CONTACT = "synthetic-contact@example.invalid"
URL_BIRTH = "https://example.invalid/collections/bess/anna-birth.txt"
URL_FAMILY = "https://example.invalid/collections/families/anna-family.txt"
URL_CHURCH = "https://example.invalid/collections/church/anna-marriage.txt"
ROW_TEXT = "Anna Beispiel, geboren 1871 in Klein Bärenthal"
QUOTE_DEATH = "gestorben 1943 in Klein Bärenthal"

ALLOWED_LOG = (
    "disclose",
    "extract_start",
    "extract_busy",
    "extract_refused",
    "extract_document",
    "extract_complete",
    "extract_failed",
    "extract_status",
    "extract_result",
)


class _CountingSession:
    """The narrow slice of ``PoliteSession`` the engine's accounting reads."""

    def __init__(self, request_count: int = 0) -> None:
        self.request_count = request_count


def _source(url: str, text: str) -> FactSource:
    return FactSource(document_url=url, evidence_text=text)


def _synthetic_graph(given_name: str, surname: str) -> PersonGraph:
    """A small but complete family graph for one synthetic subject."""
    variant_table = load_variant_table()
    graph = PersonGraph()
    if given_name == "Niemand":
        return graph
    subject = graph.get_or_create_person(given_name, surname, variant_table, 0)

    father = graph.get_or_create_person("Johann", "Beispiel", variant_table, 0)
    sibling = graph.get_or_create_person("Marie", "Beispiel", variant_table, 0)
    spouse = graph.get_or_create_person("Karl", "Beispiel", variant_table, 0)

    graph.merge_person_attrs(
        subject.id,
        birth_year="1871",
        birth_place="Klein Bärenthal",
        death_year="1943",
        death_place="Klein Bärenthal",
        emigration_destination="Kanada",
        fact_sources={
            "birth_year": _source(URL_BIRTH, ROW_TEXT),
            "birth_place": _source(URL_BIRTH, ROW_TEXT),
            "death_year": _source(URL_BIRTH, QUOTE_DEATH),
            "death_place": _source(URL_BIRTH, QUOTE_DEATH),
            "emigration_destination": _source(URL_BIRTH, ROW_TEXT),
        },
    )
    graph.add_relationship(
        Relationship(
            type="parent-child",
            person_a=father.id,
            person_b=subject.id,
            confidence=0.9,
            evidence=Evidence(
                document_url=URL_FAMILY,
                search_name=f"{given_name} {surname}",
                category="Family Histories",
                snippet_text="Vater: Johann Beispiel",
                pattern_name="family_sheet_father",
            ),
        )
    )
    graph.add_relationship(
        Relationship(
            type="sibling",
            person_a=subject.id,
            person_b=sibling.id,
            confidence=0.8,
            evidence=Evidence(
                document_url=URL_FAMILY,
                search_name=f"{given_name} {surname}",
                category="Family Histories",
                snippet_text="Geschwister: Marie Beispiel",
                pattern_name="family_sheet_sibling",
            ),
        )
    )
    graph.record_marriage(
        subject.id,
        spouse.id,
        "1895",
        "Klein Bärenthal",
        {
            "marriage_year": _source(URL_CHURCH, "Getraut 1895 in Klein Bärenthal"),
            "marriage_place": _source(URL_CHURCH, "Getraut 1895 in Klein Bärenthal"),
        },
    )
    return graph


def _install_synthetic(
    monkeypatch: pytest.MonkeyPatch,
    crawl: Callable[..., PersonGraph],
) -> None:
    monkeypatch.setattr(odessa_tool.crawl, "run_crawl", crawl)


def _full_body(calls: list[str]) -> Callable[..., PersonGraph]:
    def crawl(config: Any, logger: Any, state: Any, document_texts: dict[str, str]):
        calls.append(config.given_name)
        state.session = _CountingSession(7)
        document_texts[URL_BIRTH] = ROW_TEXT
        document_texts[URL_FAMILY] = "Vater: Johann Beispiel"
        graph = _synthetic_graph(config.given_name, config.surname)
        logger.info(
            "Searching 16 of 16 categories: " + ", ".join(ODESSA_CATEGORIES)
        )
        logger.warning(
            "    Request failed for '%s %s' / Cemetery Records: offline",
            config.given_name,
            config.surname,
        )
        logger.info(
            "Crawl finished: %d people, %d relationships, 7 requests used "
            "(0 served from cache).",
            len(list(graph.people())),
            len(list(graph.relationships())),
        )
        return graph

    return crawl


def _service(contact: str = SYNTHETIC_CONTACT) -> ToolService:
    return ToolService(
        config_loader=lambda: Config(
            contact=contact,
            request_delay_seconds=1.0,
            max_requests=100,
        )
    )


@pytest.fixture
def state_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect every gitignored run-state path to a throwaway directory."""
    root = tmp_path / "state"
    monkeypatch.setattr(crawl_engine, "RUN_STATE_ROOT", root / "runs")
    monkeypatch.setattr(gate, "STATE_DIR", root)
    monkeypatch.setattr(gate, "TOKEN_DIR", root / "confirm")
    monkeypatch.setattr(tools_module, "STATE_ROOT", root / "tool_runs")
    monkeypatch.setattr(tools_module, "LOCK_PATH", root / "crawl-slot.lock")
    return root


async def _wait_for_status(
    service: ToolService, run_id: str, attempts: int = 500
) -> dict[str, Any]:
    for _ in range(attempts):
        payload = json.loads(await service.extract_status(run_id))
        if payload["status"] in {"complete", "failed", "interrupted", "unknown"}:
            return payload
        await asyncio.sleep(0.01)
    raise AssertionError(f"run {run_id} never reached a terminal status")


def test_disclose_returns_the_disclosure_run_id_and_one_shot_token(
    state_root: Path,
) -> None:
    service = _service()

    payload = json.loads(asyncio.run(service.disclose()))

    assert set(payload) == {"disclosure", "run_id", "confirm_token"}
    assert "odessa3.org" in payload["disclosure"]
    assert SYNTHETIC_CONTACT in payload["disclosure"]
    assert "1 s" in payload["disclosure"]
    assert "100" in payload["disclosure"]
    assert payload["run_id"]
    assert payload["confirm_token"]
    assert (state_root / "confirm").is_dir()


def test_short_tool_sequence_returns_the_complete_fact_set(
    monkeypatch: pytest.MonkeyPatch, state_root: Path
) -> None:
    calls: list[str] = []
    _install_synthetic(monkeypatch, _full_body(calls))
    service = _service()

    async def scenario() -> tuple[dict[str, Any], ...]:
        disclosed = json.loads(await service.disclose())
        started = json.loads(
            await service.extract_start(
                "Anna", "Beispiel", disclosed["run_id"], disclosed["confirm_token"]
            )
        )
        status = await _wait_for_status(service, disclosed["run_id"])
        result = json.loads(await service.extract_result(disclosed["run_id"]))
        return disclosed, started, status, result

    disclosed, started, status, result = asyncio.run(scenario())

    assert started == {
        "run_id": disclosed["run_id"],
        "status": "running",
        "request_count": 0,
    }
    assert status["status"] == "complete"
    assert status["request_count"] == 7
    assert result["run_id"] == disclosed["run_id"]
    assert result["request_count"] == 7
    assert result["match_status"] == "matched"
    fields = {record["field"] for record in result["facts"]}
    assert {
        "birth_year",
        "birth_place",
        "death_year",
        "death_place",
        "emigration_destination",
        "parent-child",
        "sibling",
        "marriage_year",
        "marriage_place",
    } <= fields
    for record in result["facts"]:
        assert record["quotation"]
        assert record["document_url"]
    by_name = {status["name"]: status["status"] for status in result["collections"]}
    assert len(result["collections"]) == 16
    assert by_name["Cemetery Records"] == "unfetchable"
    assert calls == ["Anna"]


def test_no_match_is_a_result_rather_than_an_error(
    monkeypatch: pytest.MonkeyPatch, state_root: Path
) -> None:
    _install_synthetic(monkeypatch, _full_body([]))
    service = _service()

    async def scenario() -> dict[str, Any]:
        disclosed = json.loads(await service.disclose())
        await service.extract_start(
            "Niemand", "Beispiel", disclosed["run_id"], disclosed["confirm_token"]
        )
        await _wait_for_status(service, disclosed["run_id"])
        return json.loads(await service.extract_result(disclosed["run_id"]))

    result = asyncio.run(scenario())

    assert result["match_status"] == "no_match"
    assert result["facts"] == []


def test_a_matched_person_with_no_citable_facts_is_not_no_match(
    monkeypatch: pytest.MonkeyPatch, state_root: Path
) -> None:
    def root_only(config: Any, logger: Any, state: Any, document_texts: dict[str, str]):
        state.session = _CountingSession(2)
        variant_table = load_variant_table()
        graph = PersonGraph()
        graph.get_or_create_person(config.given_name, config.surname, variant_table, 0)
        logger.info(
            "Crawl finished: %d people, %d relationships, 2 requests used "
            "(0 served from cache).",
            len(list(graph.people())),
            len(list(graph.relationships())),
        )
        return graph

    _install_synthetic(monkeypatch, root_only)
    service = _service()

    async def scenario() -> dict[str, Any]:
        disclosed = json.loads(await service.disclose())
        await service.extract_start(
            "Anna", "Beispiel", disclosed["run_id"], disclosed["confirm_token"]
        )
        await _wait_for_status(service, disclosed["run_id"])
        return json.loads(await service.extract_result(disclosed["run_id"]))

    result = asyncio.run(scenario())

    assert result["match_status"] == "matched"
    assert result["facts"] == []


def test_a_bad_token_is_refused_before_any_crawl(
    monkeypatch: pytest.MonkeyPatch, state_root: Path
) -> None:
    calls: list[str] = []
    _install_synthetic(monkeypatch, _full_body(calls))
    service = _service()

    payload = json.loads(
        asyncio.run(
            service.extract_start("Anna", "Beispiel", "run-bad", "not-the-token")
        )
    )

    assert payload["status"] == "refused"
    assert payload["error"]["code"] == "invalid_token"
    assert calls == []


def test_a_reused_token_is_refused_before_any_second_crawl(
    monkeypatch: pytest.MonkeyPatch, state_root: Path
) -> None:
    calls: list[str] = []
    _install_synthetic(monkeypatch, _full_body(calls))
    service = _service()

    async def scenario() -> dict[str, Any]:
        disclosed = json.loads(await service.disclose())
        first = json.loads(
            await service.extract_start(
                "Anna", "Beispiel", disclosed["run_id"], disclosed["confirm_token"]
            )
        )
        assert first["status"] == "running"
        await _wait_for_status(service, disclosed["run_id"])
        return json.loads(
            await service.extract_start(
                "Anna", "Beispiel", disclosed["run_id"], disclosed["confirm_token"]
            )
        )

    refused = asyncio.run(scenario())

    assert refused["status"] == "refused"
    assert refused["error"]["code"] == "invalid_token"
    assert calls == ["Anna"]


def test_empty_contact_refuses_with_no_live_request_and_no_token_burn(
    monkeypatch: pytest.MonkeyPatch, state_root: Path
) -> None:
    calls: list[str] = []
    _install_synthetic(monkeypatch, _full_body(calls))
    settings = {"contact": ""}
    service = ToolService(config_loader=lambda: Config(contact=settings["contact"]))

    attempts: list[Any] = []

    def no_network(self: socket.socket, address: Any) -> None:
        attempts.append(address)
        raise AssertionError("the empty-contact refusal attempted a live request")

    monkeypatch.setattr(socket.socket, "connect", no_network)

    async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
        disclosed = json.loads(await service.disclose())
        refused = json.loads(
            await service.extract_start(
                "Anna", "Beispiel", disclosed["run_id"], disclosed["confirm_token"]
            )
        )
        # The token was not consumed by the refusal: supplying the contact
        # afterwards starts the one live run.
        settings["contact"] = SYNTHETIC_CONTACT
        accepted = json.loads(
            await service.extract_start(
                "Anna", "Beispiel", disclosed["run_id"], disclosed["confirm_token"]
            )
        )
        await _wait_for_status(service, disclosed["run_id"])
        return refused, accepted

    refused, accepted = asyncio.run(scenario())

    assert refused["status"] == "refused"
    assert refused["error"]["code"] == "contact_required"
    assert "contact" in refused["error"]["message"].lower()
    assert attempts == []
    assert calls == ["Anna"]
    assert accepted["status"] == "running"


def test_concurrent_starts_serialize_with_a_structured_busy_result(
    monkeypatch: pytest.MonkeyPatch, state_root: Path
) -> None:
    reached = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def blocking(config: Any, logger: Any, state: Any, document_texts: dict[str, str]):
        calls.append(config.given_name)
        state.session = _CountingSession(3)
        graph = _synthetic_graph(config.given_name, config.surname)
        reached.set()
        if not release.wait(5):
            raise AssertionError("the test never released the synthetic crawl")
        logger.info(
            "Crawl finished: %d people, %d relationships, 3 requests used "
            "(0 served from cache).",
            len(list(graph.people())),
            len(list(graph.relationships())),
        )
        return graph

    _install_synthetic(monkeypatch, blocking)
    service = _service()

    async def scenario() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        first = json.loads(await service.disclose())
        second = json.loads(await service.disclose())
        started = json.loads(
            await service.extract_start(
                "Anna", "Beispiel", first["run_id"], first["confirm_token"]
            )
        )
        assert await asyncio.to_thread(reached.wait, 5)
        busy = json.loads(
            await service.extract_start(
                "Ada", "Beispiel", second["run_id"], second["confirm_token"]
            )
        )
        release.set()
        status = await _wait_for_status(service, first["run_id"])
        return started, busy, status

    started, busy, status = asyncio.run(scenario())

    assert started["status"] == "running"
    assert busy["status"] == "busy"
    assert busy["error"]["code"] == "run_active"
    assert status["status"] == "complete"
    assert calls == ["Anna"], "two crawls ran beside each other"


def _hold_crawl_slot(
    lock_path: str, ready: Any, release: Any
) -> None:
    """Child process body: hold the on-disk crawl slot until released."""
    import fcntl

    with open(lock_path, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        ready.set()
        release.wait(10)
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def test_a_second_process_cannot_take_the_crawl_slot(
    monkeypatch: pytest.MonkeyPatch, state_root: Path
) -> None:
    calls: list[str] = []
    _install_synthetic(monkeypatch, _full_body(calls))
    service = _service()
    context = multiprocessing.get_context("fork")
    ready = context.Event()
    release = context.Event()
    tools_module.LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    holder = context.Process(
        target=_hold_crawl_slot,
        args=(str(tools_module.LOCK_PATH), ready, release),
        daemon=True,
    )
    holder.start()
    assert ready.wait(5), "the other process never took the crawl slot"

    async def scenario() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        disclosed = json.loads(await service.disclose())
        busy = json.loads(
            await service.extract_start(
                "Anna", "Beispiel", disclosed["run_id"], disclosed["confirm_token"]
            )
        )
        release.set()
        holder.join(10)
        # The busy refusal did not consume the one-shot token.
        started = json.loads(
            await service.extract_start(
                "Anna", "Beispiel", disclosed["run_id"], disclosed["confirm_token"]
            )
        )
        status = await _wait_for_status(service, disclosed["run_id"])
        return busy, started, status

    try:
        busy, started, status = asyncio.run(scenario())
    finally:
        release.set()
        holder.join(10)
        if holder.is_alive():
            holder.terminate()

    assert busy["status"] == "busy"
    assert busy["error"]["code"] == "run_active"
    assert started["status"] == "running"
    assert status["status"] == "complete"
    assert calls == ["Anna"]


def test_budget_exhaustion_is_a_loud_structured_guard(
    monkeypatch: pytest.MonkeyPatch, state_root: Path
) -> None:
    def exhausted(config: Any, logger: Any, state: Any, document_texts: dict[str, str]):
        state.session = _CountingSession(100)
        document_texts[URL_BIRTH] = ROW_TEXT
        logger.info("[depth 0] Searching for Synthetic Person (tier: self)")
        raise RequestBudgetExceeded("synthetic budget guard")

    _install_synthetic(monkeypatch, exhausted)
    service = _service()

    async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
        disclosed = json.loads(await service.disclose())
        await service.extract_start(
            "Anna", "Beispiel", disclosed["run_id"], disclosed["confirm_token"]
        )
        status = await _wait_for_status(service, disclosed["run_id"])
        result = json.loads(await service.extract_result(disclosed["run_id"]))
        return status, result

    status, result = asyncio.run(scenario())

    assert status["status"] == "failed"
    assert status["request_count"] == 100
    assert result["status"] == "failed"
    assert result["request_count"] == 100
    assert result["error"]["code"] == "budget_exhausted"
    assert "facts" not in result or result["facts"] == []


def test_a_finished_sidecar_without_a_live_serializer_task_is_interrupted(
    state_root: Path,
) -> None:
    service = _service()
    run_id = "run-orphaned-after-finish"
    sidecar = crawl_engine.sidecar_path(run_id)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(
        json.dumps({"event": "finished", "request_count": 7, "documents": 0}) + "\n",
        encoding="utf-8",
    )
    tools_module._write_state(
        run_id,
        {
            "run_id": run_id,
            "status": "running",
            "request_count": 0,
            "result": None,
        },
    )

    payload = json.loads(asyncio.run(service.extract_status(run_id)))

    assert payload["status"] == "interrupted"
    assert payload["request_count"] == 7


def test_a_serializer_failure_is_a_loud_failed_state(
    monkeypatch: pytest.MonkeyPatch, state_root: Path
) -> None:
    _install_synthetic(monkeypatch, _full_body([]))

    def explode(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("synthetic serialization failure")

    monkeypatch.setattr(tools_module, "serialize_result", explode)
    service = _service()

    async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
        disclosed = json.loads(await service.disclose())
        await service.extract_start(
            "Anna", "Beispiel", disclosed["run_id"], disclosed["confirm_token"]
        )
        status = await _wait_for_status(service, disclosed["run_id"])
        result = json.loads(await service.extract_result(disclosed["run_id"]))
        return status, result

    status, result = asyncio.run(scenario())

    assert status["status"] == "failed"
    assert result["status"] == "failed"
    assert result["error"]["code"] == "serialize_failed"


def test_unknown_run_status_is_structured(state_root: Path) -> None:
    service = _service()

    payload = json.loads(asyncio.run(service.extract_status("run-never-started")))

    assert payload == {
        "run_id": "run-never-started",
        "status": "unknown",
        "request_count": 0,
    }


def test_server_logs_emit_urls_and_counts_but_never_row_text(
    monkeypatch: pytest.MonkeyPatch,
    state_root: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _install_synthetic(monkeypatch, _full_body([]))
    service = _service()

    async def scenario() -> None:
        disclosed = json.loads(await service.disclose())
        await service.extract_start(
            "Anna", "Beispiel", disclosed["run_id"], disclosed["confirm_token"]
        )
        await _wait_for_status(service, disclosed["run_id"])
        await service.extract_result(disclosed["run_id"])

    with caplog.at_level(logging.INFO, logger="odessa_mcp"):
        asyncio.run(scenario())

    messages = [record.getMessage() for record in caplog.records]
    assert messages, "the server emitted no log records"
    for message in messages:
        assert message.split(" ", 1)[0] in ALLOWED_LOG, message
        assert ROW_TEXT not in message
        assert QUOTE_DEATH not in message
        assert "Vater: Johann Beispiel" not in message
    joined = "\n".join(messages)
    assert URL_BIRTH in joined
    assert "requests=7" in joined


def test_the_dependency_logger_boundary_is_closed() -> None:
    names = ("odessa", "odessa_tool", "odessa_tool.graph", "odessa_mcp")
    saved: dict[str, tuple[int, bool, list[logging.Handler]]] = {}
    for name in names:
        target = logging.getLogger(name)
        saved[name] = (target.level, target.propagate, list(target.handlers))
    try:
        server_module.configure_logging()

        for name in ("odessa", "odessa_tool", "odessa_tool.graph"):
            dependency = logging.getLogger(name)
            assert dependency.propagate is False
            assert dependency.level >= logging.ERROR
            assert any(
                isinstance(handler, logging.NullHandler)
                for handler in dependency.handlers
            )
        assert logging.getLogger("odessa_mcp").propagate is False
    finally:
        for name, (level, propagate, handlers) in saved.items():
            target = logging.getLogger(name)
            target.handlers[:] = handlers
            target.setLevel(level)
            target.propagate = propagate


# --- real stdio launch -----------------------------------------------------

LAUNCHER_SOURCE = textwrap.dedent(
    '''\
    """Offline launcher: the real stdio entry point over synthetic crawl data."""
    import os
    import socket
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

    marker = Path(os.environ["ODESSA_MCP_TEST_MARKER"])
    socket_log = Path(os.environ["ODESSA_MCP_TEST_SOCKETS"])

    def no_network(self, address):
        with socket_log.open("a", encoding="utf-8") as handle:
            handle.write(f"{address}\\n")
        raise RuntimeError("network disabled in the offline stdio test")

    socket.socket.connect = no_network

    import odessa_tool.crawl
    from odessa_tool.config import ODESSA_CATEGORIES
    from odessa_tool.graph import PersonGraph
    from odessa_tool.models import Evidence, FactSource, Relationship
    from odessa_tool.normalization import load_variant_table

    URL_BIRTH = "https://example.invalid/collections/bess/anna-birth.txt"
    URL_FAMILY = "https://example.invalid/collections/families/anna-family.txt"
    URL_CHURCH = "https://example.invalid/collections/church/anna-marriage.txt"
    ROW_TEXT = "Anna Beispiel, geboren 1871 in Klein Bärenthal"
    QUOTE_DEATH = "gestorben 1943 in Klein Bärenthal"

    class CountingSession:
        def __init__(self, count=0):
            self.request_count = count

    def source(url, text):
        return FactSource(document_url=url, evidence_text=text)

    def synthetic_graph(given_name, surname):
        variant_table = load_variant_table()
        graph = PersonGraph()
        if given_name == "Niemand":
            return graph
        subject = graph.get_or_create_person(given_name, surname, variant_table, 0)
        father = graph.get_or_create_person("Johann", "Beispiel", variant_table, 0)
        sibling = graph.get_or_create_person("Marie", "Beispiel", variant_table, 0)
        spouse = graph.get_or_create_person("Karl", "Beispiel", variant_table, 0)
        graph.merge_person_attrs(
            subject.id,
            birth_year="1871",
            birth_place="Klein Bärenthal",
            death_year="1943",
            death_place="Klein Bärenthal",
            emigration_destination="Kanada",
            fact_sources={
                "birth_year": source(URL_BIRTH, ROW_TEXT),
                "birth_place": source(URL_BIRTH, ROW_TEXT),
                "death_year": source(URL_BIRTH, QUOTE_DEATH),
                "death_place": source(URL_BIRTH, QUOTE_DEATH),
                "emigration_destination": source(URL_BIRTH, ROW_TEXT),
            },
        )
        graph.add_relationship(Relationship(
            type="parent-child",
            person_a=father.id,
            person_b=subject.id,
            confidence=0.9,
            evidence=Evidence(
                document_url=URL_FAMILY,
                search_name=f"{given_name} {surname}",
                category="Family Histories",
                snippet_text="Vater: Johann Beispiel",
                pattern_name="family_sheet_father",
            ),
        ))
        graph.add_relationship(Relationship(
            type="sibling",
            person_a=subject.id,
            person_b=sibling.id,
            confidence=0.8,
            evidence=Evidence(
                document_url=URL_FAMILY,
                search_name=f"{given_name} {surname}",
                category="Family Histories",
                snippet_text="Geschwister: Marie Beispiel",
                pattern_name="family_sheet_sibling",
            ),
        ))
        graph.record_marriage(
            subject.id,
            spouse.id,
            "1895",
            "Klein Bärenthal",
            {
                "marriage_year": source(URL_CHURCH, "Getraut 1895 in Klein Bärenthal"),
                "marriage_place": source(URL_CHURCH, "Getraut 1895 in Klein Bärenthal"),
            },
        )
        return graph

    def synthetic_run_crawl(config, logger, state=None, document_texts=None, **kwargs):
        with marker.open("a", encoding="utf-8") as handle:
            handle.write(f"{config.given_name} {config.surname}\\n")
        if document_texts is None:
            document_texts = {}
        if state is not None:
            state.session = CountingSession(7)
        document_texts[URL_BIRTH] = ROW_TEXT
        document_texts[URL_FAMILY] = "Vater: Johann Beispiel"
        graph = synthetic_graph(config.given_name, config.surname)
        logger.info("Searching 16 of 16 categories: " + ", ".join(ODESSA_CATEGORIES))
        logger.warning(
            "    Request failed for '%s %s' / Cemetery Records: offline",
            config.given_name,
            config.surname,
        )
        logger.info(
            "Crawl finished: %d people, %d relationships, 7 requests used "
            "(0 served from cache).",
            len(list(graph.people())),
            len(list(graph.relationships())),
        )
        return graph

    odessa_tool.crawl.run_crawl = synthetic_run_crawl

    from odessa_mcp.server import main

    main()
    '''
)


def _launcher(tmp_path: Path, contact: str) -> tuple[Path, Path, Path, Path]:
    """Write the synthetic launcher, its .env, and the spy paths."""
    scripts = tmp_path / "launcher"
    scripts.mkdir()
    launcher = scripts / "offline_server.py"
    launcher.write_text(LAUNCHER_SOURCE, encoding="utf-8")
    env_file = tmp_path / "synthetic.env"
    env_file.write_text(
        f"ODESSA_CONTACT={contact}\n",
        encoding="utf-8",
    )
    marker = tmp_path / "crawl_invocations.txt"
    sockets = tmp_path / "socket_attempts.txt"
    return launcher, env_file, marker, sockets


def _server_params(
    launcher: Path,
    env_file: Path,
    marker: Path,
    sockets: Path,
    tmp_path: Path,
) -> StdioServerParameters:
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "ODESSA_MCP_TEST_STATE": str(tmp_path / "state"),
        "ODESSA_MCP_TEST_ENV": str(env_file),
        "ODESSA_MCP_TEST_MARKER": str(marker),
        "ODESSA_MCP_TEST_SOCKETS": str(sockets),
    }
    return StdioServerParameters(
        command=sys.executable,
        args=[str(launcher)],
        env=env,
        cwd=str(REPO_ROOT),
    )


async def _call(session: ClientSession, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    result = await session.call_tool(name, arguments)
    assert not getattr(result, "is_error", False), result
    return json.loads(result.content[0].text)


async def _poll(
    session: ClientSession, run_id: str, attempts: int = 500
) -> dict[str, Any]:
    for _ in range(attempts):
        payload = await _call(session, "extract_status", {"run_id": run_id})
        if payload["status"] in {"complete", "failed", "interrupted", "unknown"}:
            return payload
        await asyncio.sleep(0.02)
    raise AssertionError(f"run {run_id} never reached a terminal status")


def test_stdio_launch_drives_the_short_tool_sequence(tmp_path: Path) -> None:
    launcher, env_file, marker, sockets = _launcher(tmp_path, SYNTHETIC_CONTACT)
    params = _server_params(launcher, env_file, marker, sockets, tmp_path)
    errlog = tmp_path / "server-stderr.txt"
    outcome: dict[str, Any] = {}

    async def drive() -> None:
        with errlog.open("w", encoding="utf-8") as errors:
            async with stdio_client(params, errlog=errors) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    outcome["tools"] = sorted(tool.name for tool in listed.tools)
                    outcome["schemas"] = {
                        tool.name: tool.input_schema for tool in listed.tools
                    }
                    outcome["described"] = all(
                        tool.description for tool in listed.tools
                    )

                    disclosed = await _call(session, "disclose", {})
                    outcome["disclosed"] = disclosed
                    started = await _call(
                        session,
                        "extract_start",
                        {
                            "given_name": "Anna",
                            "surname": "Beispiel",
                            "run_id": disclosed["run_id"],
                            "confirm_token": disclosed["confirm_token"],
                        },
                    )
                    outcome["started"] = started
                    outcome["status"] = await _poll(session, disclosed["run_id"])
                    outcome["result"] = await _call(
                        session, "extract_result", {"run_id": disclosed["run_id"]}
                    )

                    refused = await _call(
                        session,
                        "extract_start",
                        {
                            "given_name": "Anna",
                            "surname": "Beispiel",
                            "run_id": "run-bad",
                            "confirm_token": "not-the-token",
                        },
                    )
                    outcome["refused"] = refused

                    nobody = await _call(session, "disclose", {})
                    await _call(
                        session,
                        "extract_start",
                        {
                            "given_name": "Niemand",
                            "surname": "Beispiel",
                            "run_id": nobody["run_id"],
                            "confirm_token": nobody["confirm_token"],
                        },
                    )
                    await _poll(session, nobody["run_id"])
                    outcome["no_match"] = await _call(
                        session, "extract_result", {"run_id": nobody["run_id"]}
                    )

    asyncio.run(asyncio.wait_for(drive(), timeout=60))

    assert outcome["tools"] == [
        "disclose",
        "extract_result",
        "extract_start",
        "extract_status",
    ]
    assert outcome["described"] is True
    assert set(outcome["schemas"]["extract_start"]["properties"]) == {
        "given_name",
        "surname",
        "run_id",
        "confirm_token",
    }
    assert set(outcome["schemas"]["extract_status"]["properties"]) == {"run_id"}
    assert set(outcome["schemas"]["extract_result"]["properties"]) == {"run_id"}
    assert outcome["schemas"]["disclose"]["properties"] == {}
    assert outcome["started"]["status"] == "running"
    assert outcome["status"]["status"] == "complete"
    assert outcome["status"]["request_count"] == 7
    result = outcome["result"]
    assert result["match_status"] == "matched"
    fields = {record["field"] for record in result["facts"]}
    assert {"birth_year", "parent-child", "marriage_year"} <= fields
    assert all(record["quotation"] and record["document_url"] for record in result["facts"])
    assert len(result["collections"]) == 16
    assert outcome["refused"]["status"] == "refused"
    assert outcome["refused"]["error"]["code"] == "invalid_token"
    assert outcome["no_match"]["match_status"] == "no_match"

    # Only the two authorized runs reached the crawler; the bad token did not.
    assert marker.read_text(encoding="utf-8").splitlines() == [
        "Anna Beispiel",
        "Niemand Beispiel",
    ]
    assert not sockets.exists() or sockets.read_text(encoding="utf-8") == ""

    # The server's stderr carries URLs and counts, never row text or quotations.
    stderr = errlog.read_text(encoding="utf-8")
    assert ROW_TEXT not in stderr
    assert QUOTE_DEATH not in stderr
    assert URL_BIRTH in stderr


def test_stdio_launch_refuses_an_empty_contact_without_a_crawl(
    tmp_path: Path,
) -> None:
    launcher, env_file, marker, sockets = _launcher(tmp_path, "")
    params = _server_params(launcher, env_file, marker, sockets, tmp_path)
    errlog = tmp_path / "server-stderr.txt"
    outcome: dict[str, Any] = {}

    async def drive() -> None:
        with errlog.open("w", encoding="utf-8") as errors:
            async with stdio_client(params, errlog=errors) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    disclosed = await _call(session, "disclose", {})
                    outcome["refused"] = await _call(
                        session,
                        "extract_start",
                        {
                            "given_name": "Anna",
                            "surname": "Beispiel",
                            "run_id": disclosed["run_id"],
                            "confirm_token": disclosed["confirm_token"],
                        },
                    )

    asyncio.run(asyncio.wait_for(drive(), timeout=60))

    assert outcome["refused"]["status"] == "refused"
    assert outcome["refused"]["error"]["code"] == "contact_required"
    assert not marker.exists() or marker.read_text(encoding="utf-8") == ""
    assert not sockets.exists() or sockets.read_text(encoding="utf-8") == ""


def test_module_entry_point_launches_over_stdio(tmp_path: Path) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "odessa_mcp.server"],
        env={
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT),
        },
        cwd=str(REPO_ROOT),
    )
    errlog = tmp_path / "entry-stderr.txt"
    tools: list[str] = []

    async def drive() -> None:
        with errlog.open("w", encoding="utf-8") as errors:
            async with stdio_client(params, errlog=errors) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    tools.extend(sorted(tool.name for tool in listed.tools))

    asyncio.run(asyncio.wait_for(drive(), timeout=30))

    assert tools == [
        "disclose",
        "extract_result",
        "extract_start",
        "extract_status",
    ]
